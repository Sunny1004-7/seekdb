"""Real SQL throughput adapter. Run --help; credentials are environment-only.

No oracle/model fixture is opened here. All embeddings are database AI columns;
all candidate selection, ranks, RRF and legality checks execute as SQL.
"""
import argparse
from collections import OrderedDict
import decimal
from concurrent.futures import ThreadPoolExecutor
import contextlib
import datetime as dt
import fcntl
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import queue
import re
import socket
import struct
import sys
import threading
import time
import uuid
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pymysql
from pymysql.constants import CLIENT, COMMAND, FIELD_TYPE, FLAG
from pymysql.protocol import EOFPacketWrapper, FieldDescriptorPacket

FIELDS = ('title', 'description', 'image_uri', 'image_revision', 'tags', 'created_at',
          'visibility', 'allowed_principals')
ROUTES = ('fts', 'text_text', 'text_image', 'image_image')
ADMIN = {'reset', 'checkpoint', 'stats', 'read_rows', 'audit', 'capabilities'}
CAPABILITIES = ('database_ai_columns', 'typed_image_input', 'database_fusion',
                'snapshot_reads', 'ready_includes_indexes', 'full_process_resources',
                'concurrent_visibility_audit')


def encoded(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def fingerprint(value):
    canonical = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    return hashlib.sha256(canonical.encode()).hexdigest()


def utc(value):
    if isinstance(value, str):
        value = dt.datetime.fromisoformat(value.replace('Z', '+00:00'))
    if value.tzinfo is None:
        value = value.replace(tzinfo=dt.timezone.utc)
    return value.astimezone(dt.timezone.utc)


def identifier(value):
    if not re.fullmatch(r'[a-z][a-z0-9_]{0,40}', value):
        raise ValueError('invalid configured SQL identifier')
    return value


# The search SELECT returns six numeric fields. Unknown projections, client
# capability sets and argument types use PyMySQL's standard text cursor.
SEARCH_FIELDS = ('tenant_id', 'doc_id', 'content_version', 'fusion_score', 'legal', 'is_hit')
FIXED_NUMBERS = {FIELD_TYPE.TINY: 'b', FIELD_TYPE.SHORT: 'h', FIELD_TYPE.INT24: 'i',
                 FIELD_TYPE.LONG: 'i', FIELD_TYPE.LONGLONG: 'q', FIELD_TYPE.FLOAT: 'f',
                 FIELD_TYPE.DOUBLE: 'd'}
DECIMAL_TYPES = (FIELD_TYPE.DECIMAL, FIELD_TYPE.NEWDECIMAL)


class SearchProtocolError(RuntimeError):
    pass


def search_metadata(conn, count, decode):
    if count > 4096:
        raise SearchProtocolError('invalid server column count')
    fields = []
    for _ in range(count):
        if decode:
            fields.append(conn._read_packet(FieldDescriptorPacket))
        else:
            conn._read_packet()
    if count and not conn._read_packet().is_eof_packet():
        raise SearchProtocolError('invalid metadata terminator')
    return fields


def supported_search_fields(fields):
    names = tuple(f.name for f in fields)
    canonical = SEARCH_FIELDS
    sparse = ('tenant_id', 'doc_id', 'content_version', 'score', 'legal', 'is_hit')
    return (names in (canonical, sparse) and
            all(f.type_code in FIXED_NUMBERS or f.type_code in DECIMAL_TYPES for f in fields))


def prepare_search(conn, statement):
    conn._execute_command(COMMAND.COM_STMT_PREPARE, statement.replace('%s', '?'))
    packet = conn._read_packet()
    if packet.read_uint8() != 0:
        raise SearchProtocolError('unexpected prepare response')
    handle = packet.read_uint32()
    columns = packet.read_uint16()
    params = packet.read_uint16()
    search_metadata(conn, params, False)
    fields = search_metadata(conn, columns, True)
    if not supported_search_fields(fields):
        conn._execute_command(COMMAND.COM_STMT_CLOSE, struct.pack('<I', handle))
        return None
    return handle, params


def search_bindings(handle, args, charset):
    types = bytearray()
    values = bytearray()
    nulls = bytearray((len(args) + 7) // 8)
    for i, arg in enumerate(args):
        if arg is None:
            types.extend((FIELD_TYPE.NULL, 0))
            nulls[i // 8] |= 1 << (i % 8)
        elif isinstance(arg, int):
            unsigned = arg > 2**63 - 1
            types.extend((FIELD_TYPE.LONGLONG, 128 if unsigned else 0))
            values.extend(struct.pack('<Q' if unsigned else '<q', arg))
        else:
            if isinstance(arg, dt.datetime):
                arg = arg.isoformat(sep=' ')
            if not isinstance(arg, str):
                raise TypeError('unexpected bound search value')
            data = arg.encode(charset)
            size = len(data)
            types.extend((FIELD_TYPE.VAR_STRING, 0))
            if size < 251:
                values.append(size)
            elif size <= 65535:
                values.extend(b'\xfc' + size.to_bytes(2, 'little'))
            elif size < 1 << 24:
                values.extend(b'\xfd' + size.to_bytes(3, 'little'))
            else:
                values.extend(b'\xfe' + size.to_bytes(8, 'little'))
            values.extend(data)
    head = struct.pack('<IBI', handle, 0, 1)
    return head + nulls + b'\x01' + types + values if args else head


def read_search_result(conn):
    count = conn._read_packet().read_length_encoded_integer()
    if not isinstance(count, int) or not 1 <= count <= 4096:
        raise SearchProtocolError('invalid result header')
    fields = search_metadata(conn, count, True)
    supported = supported_search_fields(fields)
    formats = []
    if supported:
        for field in fields:
            code = FIXED_NUMBERS.get(field.type_code)
            if code and code in 'bhiq' and field.flags & FLAG.UNSIGNED:
                code = code.upper()
            formats.append(code)
    layout = struct.Struct('<' + ''.join(formats)) if supported and all(formats) else None
    null_width = (count + 9) // 8
    rows = []
    while True:
        packet = conn._read_packet()
        if packet.is_eof_packet():
            conn.server_status = EOFPacketWrapper(packet).server_status
            # DDL can change the execution metadata of an existing prepared
            # query. Its entire result has been drained before text fallback.
            return tuple(rows) if supported else None
        if packet.read_uint8() != 0:
            raise SearchProtocolError('invalid binary row header')
        if not supported:
            continue
        nulls = int.from_bytes(packet.read(null_width), 'little')
        if layout is not None and not nulls:
            data = packet.get_all_data()
            if len(data) != 1 + null_width + layout.size:
                raise SearchProtocolError('invalid binary row length')
            rows.append(layout.unpack_from(data, 1 + null_width))
        else:
            row = []
            for i, fmt in enumerate(formats):
                if nulls & (1 << (i + 2)):
                    row.append(None)
                elif fmt:
                    row.append(packet.read_struct('<' + fmt)[0])
                else:
                    row.append(decimal.Decimal(packet.read_length_coded_string().decode('ascii')))
            rows.append(tuple(row))


def execute_prepared_search(conn, statement, args):
    plans = getattr(conn, '_mm_search_plans', None)
    if plans is None:
        conn._mm_search_plans = plans = OrderedDict()
    if statement in plans:
        plan = plans[statement]
        plans.move_to_end(statement)
    else:
        if len(plans) >= 64:
            _, expired = plans.popitem(last=False)
            if expired is not None:
                conn._execute_command(COMMAND.COM_STMT_CLOSE, struct.pack('<I', expired[0]))
        try:
            plan = prepare_search(conn, statement)
        except pymysql.MySQLError as error:
            if not error.args or error.args[0] not in (1047, 1064, 1235, 1295):
                raise
            plan = None
        plans[statement] = plan
    if plan is None:
        return None
    handle, count = plan
    if count != len(args):
        return None
    try:
        packet = search_bindings(handle, args, conn.encoding)
    except (OverflowError, TypeError, struct.error):
        # PyMySQL can still send an arbitrary precision integer, Decimal or
        # other SQL literal outside this narrow bind encoder's numeric range.
        return None
    conn._execute_command(COMMAND.COM_STMT_EXECUTE, packet)
    try:
        rows = read_search_result(conn)
    except pymysql.MySQLError as error:
        if not error.args or error.args[0] not in (1210, 1243, 1295, 1615):
            raise
        # Only these clean server ERR packets allow same-session fallback.
        # A lost connection propagates to the existing live/repeatable-read
        # policy; a pinned checkpoint is never replaced with a new session.
        if error.args[0] != 1243:
            conn._execute_command(COMMAND.COM_STMT_CLOSE, struct.pack('<I', handle))
        if error.args[0] in (1243, 1615):
            del plans[statement]
        else:
            plans[statement] = None
        return None
    if rows is None:
        conn._execute_command(COMMAND.COM_STMT_CLOSE, struct.pack('<I', handle))
        plans[statement] = None
    return rows


class AdapterError(Exception):
    def __init__(self, message, status=409):
        super().__init__(message)
        self.status = status


def required_env(name):
    value = os.environ.get(name)
    if not value:
        raise ValueError('missing required environment variable: ' + name)
    return value


class DatabaseAdapter:
    def __init__(self, config, *, diagnostics_only=False):
        self.config = config
        self.database = identifier(config['database'])
        self.model = identifier(self.database + '_model')
        self.endpoint = identifier(self.database + '_ep')
        self.root = Path(config['dataset']).resolve(strict=True)
        self.manifest = json.loads((self.root / 'manifest.json').read_text())
        self.quality = json.loads((self.root / 'quality.json').read_text())
        self.dimension = self.quality['dimension']
        if self.quality['distance'] != 'cosine' or not 1 <= self.dimension <= 4096:
            raise ValueError('this adapter configuration requires cosine and dimension 1..4096')
        self.version = self.quality['model_version']
        self.checksum = self.manifest['dataset_checksum']
        self.checked_file('base/documents.jsonl', self.checksum)
        self.checked_file('quality.json', self.manifest['files']['quality.json'])
        self.identities = config['identities']
        self.tokens = {}
        if not diagnostics_only:
            # Fixed public test identities; not production credentials.
            self.tokens = dict(config['identity_tokens'])
            if (set(self.tokens) != set(self.identities)
                    or any(not isinstance(v, str) or not v for v in self.tokens.values())
                    or len(set(self.tokens.values())) != len(self.tokens)):
                raise ValueError('distinct, nonempty identity tokens required')
        try:
            self.dsn = json.loads(required_env(config['dsn_env']))
        except json.JSONDecodeError:
            raise ValueError(config['dsn_env'] + ' must contain a JSON connection object') from None
        if not isinstance(self.dsn, dict):
            raise ValueError(config['dsn_env'] + ' must contain a JSON connection object')
        if self.dsn.get('host','localhost') not in ('localhost','127.0.0.1','::1') or self.dsn.get('unix_socket'):
            raise ValueError('resource accounting requires a local TCP database')
        self.dsn.update(database=self.database, autocommit=True, charset='utf8mb4',
                        connect_timeout=5, read_timeout=30, write_timeout=30,
                        cursorclass=pymysql.cursors.DictCursor)
        self.db_pid = self.db_start = None
        if not diagnostics_only:
            self.db_pid = int(required_env(config['database_pid_env']))
            if Path('/proc/%d/exe' % self.db_pid).resolve().name not in ('seekdb', 'observer'):
                raise ValueError('database PID must identify seekdb/observer')
            self.db_start = self.proc_stat(self.db_pid)[1]
            self.verify_listener()
        self.write_lock = threading.RLock()
        self.snapshot_lock = threading.Lock()
        self.posting_sizes = {}
        self.rare_acl_counts = {}
        self.idle_readers = queue.LifoQueue(maxsize=32)
        # Restrict simultaneous live SELECTs, preserving capacity for writes,
        # readiness and statistics on their own service threads.
        reader_limit = max(2, min(16, len(os.sched_getaffinity(0))))
        self.live_slots = threading.BoundedSemaphore(reader_limit)
        self.audit_stream = None
        self.audit_epoch = None
        self.audit_lock = threading.Lock()
        self.lifecycle = threading.Condition()
        self.active = 0
        self.resetting = False
        self.snapshots = {}
        self.epoch = None
        self.scenario = None
        self.round = None
        self.verified = False
        self.usable = False
        self.audit_queries = 0
        self.audit_violations = 0
        self.audit_chain = '0' * 64
        self.evidence = Path(config['evidence']).resolve()
        self.evidence.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.lockfile = (self.evidence / 'adapter.lock').open('a')
        fcntl.flock(self.lockfile, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def checked_file(self, relative, digest):
        # Only registered business data are admissible, even when other manifest
        # entries point at publicly readable truth or fixture files.
        if relative != 'quality.json' and relative != 'base/documents.jsonl' and not re.fullmatch(r'append-[0-9]+-[0-9]+\.csv', relative):
            raise AdapterError('unregistered business file', 400)
        path = (self.root / relative).resolve(strict=True)
        if not path.is_relative_to(self.root) or self.manifest['files'].get(relative) != digest:
            raise AdapterError('manifest/hash mismatch', 400)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise AdapterError('registered file changed', 400)
        return path

    def open_connection(self, database=True):
        options = dict(self.dsn)
        if not database:
            options.pop('database')
        conn = pymysql.connect(**options)
        try:
            self.sql(conn, "SET SESSION time_zone='+00:00'")
            self.sql(conn, "SET SESSION sql_mode='STRICT_ALL_TABLES'")
            self.sql(conn, 'SET SESSION ob_query_timeout=30000000')
            self.sql(conn, 'SET SESSION ob_trx_timeout=1800000000')
            self.sql(conn, 'SET SESSION TRANSACTION ISOLATION LEVEL REPEATABLE READ')
        except BaseException:
            if conn.open:
                conn.close()
            raise
        return conn

    @contextlib.contextmanager
    def connection(self, database=True):
        conn = self.open_connection(database)
        try:
            yield conn
        finally:
            if conn.open:
                conn.close()

    @contextlib.contextmanager
    def search_connection(self, *, check_alive=False):
        try:
            conn = self.idle_readers.get_nowait()
        except queue.Empty:
            conn = None
        if conn is not None and conn.open and check_alive:
            # Validate an idle socket before issuing a write or starting a new
            # readiness snapshot. Reconnect through open_connection to restore
            # all session settings. Never replay a transaction in this path.
            try:
                conn.ping(reconnect=False)
            except pymysql.OperationalError as error:
                if error.args[0] not in (2006, 2013):
                    if conn.open:
                        conn.close()
                    raise
                if conn.open:
                    conn.close()
                conn = None
        if conn is None or not conn.open:
            conn = self.open_connection()
        try:
            yield conn
        except BaseException:
            if conn.open:
                conn.close()
            raise
        try:
            self.idle_readers.put_nowait(conn)
        except queue.Full:
            conn.close()

    def close_idle_readers(self):
        while True:
            try:
                conn = self.idle_readers.get_nowait()
            except queue.Empty:
                return
            if conn.open:
                conn.close()

    @staticmethod
    def sql(conn, statement, args=()):
        with conn.cursor() as cur:
            cur.execute(statement, args)
            return cur.fetchall() if cur.description else []

    def snapshot(self, conn):
        self.sql(conn, 'START TRANSACTION WITH CONSISTENT SNAPSHOT')
        # Materialize the snapshot before returning its opaque session token.
        self.sql(conn, 'SELECT tenant_id,doc_id FROM docs LIMIT 1')

    def acl(self, identity, alias='d'):
        who = self.identities[identity]
        if identity == 'admin':
            raise AdapterError('admin cannot run tenant search/write workloads', 403)
        principals = ['user:' + who['user']] + ['group:' + g for g in who['groups']]
        pieces = ["%s.visibility='public'" % alias]
        args = [who['tenant_id']]
        for principal in principals:
            pieces.append('JSON_CONTAINS(%s.allowed_principals, %%s)' % alias)
            args.append(encoded(principal))
        return '%s.tenant_id=%%s AND (%s)' % (alias, ' OR '.join(pieces)), args

    @staticmethod
    def access_signature(who):
        return (who['tenant_id'], who['user'], tuple(sorted(who['groups'])))

    def measure_rare_acls(self, conn):
        # These are planner estimates. Store counts only; the selected SQL
        # independently reads every candidate in the current query snapshot.
        limit = max(self.quality['budgets'][r] for r in ROUTES if r != 'fts')
        names = sorted(n for n in self.identities if n!='admin')[:64]
        totals = {}
        counts = {}
        for name in names:
            who = self.identities[name]
            tenant = who['tenant_id']
            if tenant not in totals:
                rows = self.sql(conn, '''SELECT COUNT(*) AS n FROM (
                    SELECT 1 FROM docs d WHERE d.tenant_id=%s LIMIT %s) t''', (tenant, 8*limit))
                totals[tenant] = int(rows[0]['n'])
            if not totals[tenant]:
                continue
            # LIMIT bounds the count itself. The ACL must still examine the
            # tenant's rows when few are visible.
            pred, args = self.acl(name)
            rows = self.sql(conn, f'''SELECT COUNT(*) AS n FROM (
                SELECT 1 FROM docs d WHERE {pred} LIMIT %s) t''', args+[limit+1])
            visible = int(rows[0]['n'])
            if visible <= limit and 8*visible <= totals[tenant]:
                counts[name] = (self.access_signature(who), visible)
        self.rare_acl_counts = counts

    def predicate(self, identity, filters, alias='d'):
        if set(filters) - {'tags_all', 'created_at_gte', 'created_at_lt'}:
            raise AdapterError('unsupported filter', 400)
        pred, args = self.acl(identity, alias)
        tags = filters.get('tags_all', [])
        if not isinstance(tags, list) or len(tags) > 100 or any(not isinstance(t, str) for t in tags):
            raise AdapterError('invalid tags_all', 400)
        for tag in tags:
            pred += ' AND JSON_CONTAINS(%s.tags, %%s)' % alias
            args.append(encoded(tag))
        for key, op in [('created_at_gte', '>='), ('created_at_lt', '<')]:
            if key in filters:
                pred += ' AND %s.created_at%s%%s' % (alias, op)
                args.append(utc(filters[key]).replace(tzinfo=None))
        return pred, args

    def vector(self, value):
        if isinstance(value, bytes):
            value = value.decode()
        if isinstance(value, str):
            value = json.loads(value)
        if not isinstance(value, list) or len(value) != self.dimension or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in value) or sum(v*v for v in value) <= 0:
            raise AdapterError('invalid query vector', 400)
        return encoded(value)

    def sparse_fusion_plan(self, body, identity, term, audit_pred, audit_args):
        """Rank every logical route over one row per eligible sparse document."""
        tenant = self.identities[identity]['tenant_id']
        routes = body['routes']
        post_pred, post_args = self.predicate(identity, body.get('filter', {}), 'p')
        ctes, args, vector_args, logical_routes = [], [], [], []
        features = {}
        columns = ['p.tenant_id','p.doc_id','p.content_version',
                   f'IF(d.content_version=p.content_version AND ({audit_pred}),1,0) AS legal']
        join_lexical = ''
        if 'fts' in routes:
            text = body.get('text')
            if not isinstance(text, str) or not text:
                raise AdapterError('fts requires nonempty text', 400)
            budget = int(self.quality['budgets']['fts'])
            match = 'MATCH(d.title,d.description) AGAINST (%s IN NATURAL LANGUAGE MODE)'
            ctes.append(f"""lexical AS (
                SELECT d.tenant_id,d.doc_id,d.content_version,{match} AS relevance FROM docs d
                WHERE {audit_pred} AND d.doc_id IN (
                    SELECT i.doc_id FROM doc_tags i WHERE i.tenant_id=%s AND i.tag_hash IN (%s,'*'))
                  AND {match} ORDER BY relevance DESC,d.doc_id LIMIT {budget})""")
            args.extend([text] + audit_args + [tenant,term,text])
            join_lexical = """LEFT JOIN lexical l ON l.tenant_id=p.tenant_id AND l.doc_id=p.doc_id
                                AND l.content_version=p.content_version"""
        for route in routes:
            weight = float(self.quality['weights'][route])
            budget = int(self.quality['budgets'][route])
            if not 1 <= budget <= 10000 or not math.isfinite(weight) or weight < 0:
                raise AdapterError('invalid frozen route parameters')
            if route == 'fts':
                signature = ('fts',)
                columns.extend(['l.doc_id IS NOT NULL AS has_fts','l.relevance AS value_fts'])
                features[signature] = ('fts', 'DESC')
            else:
                col = 'text_vec' if route == 'text_text' else 'image_vec'
                vector = self.vector(body.get('image_vector' if route == 'image_image' else 'text_vector'))
                signature = (col, vector)
                if signature not in features:
                    name = str(len(features))
                    columns.extend([f'd.{col} IS NOT NULL AS has_{name}',
                                    f'cosine_distance(d.{col},%s) AS value_{name}'])
                    vector_args.append(vector)
                    features[signature] = (name, 'ASC')
            name, _ = features[signature]
            logical_routes.append((name, budget, weight))
        ctes.append(f"""eligible AS (
            SELECT /*+ LEADING(p d) USE_NL(d) */ {','.join(columns)}
            FROM doc_tags p JOIN docs d ON d.tenant_id=p.tenant_id AND d.doc_id=p.doc_id
            {join_lexical}
            WHERE p.tenant_id=%s AND p.tag_hash IN (%s,'*')
            AND {post_pred})""")
        args.extend(audit_args + vector_args + [tenant, term] + post_args)
        ranks = [f'ROW_NUMBER() OVER(ORDER BY has_{n} DESC,value_{n} {order},doc_id) AS rank_{n}'
                 for n, order in features.values()]
        ctes.append('ranked AS (SELECT eligible.*,'+','.join(ranks)+' FROM eligible)')
        contributions, candidates = [], []
        for name, budget, weight in logical_routes:
            allowed = f'(has_{name} AND rank_{name}<={budget})'
            candidates.append(allowed)
            contributions.append(f'IF({allowed},{self.frozen_weight_sql(weight)}/(60+rank_{name}),0)')
        ctes.append('fused AS (SELECT tenant_id,doc_id,content_version,legal,'+
                    '+'.join(contributions)+' AS score FROM ranked WHERE '+' OR '.join(candidates)+')')
        sort = 'ORDER BY score DESC,doc_id'
        return ('WITH '+','.join(ctes)+f""" SELECT tenant_id,doc_id,content_version,score,legal,
                ROW_NUMBER() OVER({sort})<={body['top_k']} AS is_hit FROM fused {sort}"""), args

    @staticmethod
    def frozen_weight_sql(weight):
        # Keep identical statements for exactly representable existing literals.
        literal = f'{weight:e}'
        return literal if float(literal) == weight else f'{weight:.16e}'

    def check_empty_route_input(self, route, body):
        weight = float(self.quality['weights'][route])
        if not math.isfinite(weight) or weight < 0:
            raise AdapterError('invalid frozen route parameters')
        if route == 'fts':
            if not isinstance(body.get('text'), str) or not body['text']:
                raise AdapterError('fts requires nonempty text', 400)
            return
        value = body.get('image_vector' if route == 'image_image' else 'text_vector')
        if isinstance(value, (str, bytes)):
            value = json.loads(value)
        if not isinstance(value, list) or len(value) != self.dimension:
            raise AdapterError('invalid query vector', 400)
        try:
            for element in value:
                if isinstance(element, bool) or not isinstance(element, (int, float)) or not math.isfinite(element):
                    raise AdapterError('invalid query vector', 400)
                struct.pack('<f', element)
        except (OverflowError, struct.error):
            raise AdapterError('invalid query vector', 400) from None

    def search_sql(self, body, identity):
        if body.get('model_version') != self.version or body.get('mode') != 'ann' or body.get('rerank') is not False:
            raise AdapterError('model/mode/rerank mismatch', 400)
        routes = body.get('routes')
        top_k = body.get('top_k')
        if not isinstance(routes, list) or not routes or len(routes) != len(set(routes)) or set(routes) - set(ROUTES):
            raise AdapterError('invalid routes', 400)
        if type(top_k) is not int or not 1 <= top_k <= self.quality['max_top_k']:
            raise AdapterError('invalid top_k', 400)
        filters = body.get('filter', {})
        audit_pred, audit_args = self.predicate(identity, filters)
        empty_routes = [route for route in routes if self.quality['budgets'][route] == 0]
        if empty_routes:
            for route in empty_routes:
                self.check_empty_route_input(route, body)
            routes = [route for route in routes if route not in empty_routes]
            if not routes:
                return ("SELECT d.tenant_id,d.doc_id,d.content_version,0e0 AS fusion_score,"
                        "1 AS legal,0 AS is_hit FROM docs d WHERE (" + audit_pred + ") AND 1=0"), audit_args
            body = dict(body, routes=routes)
        pred, filter_args = audit_pred, audit_args
        route_ctes, ranked_routes, args = [], [], []
        shared_routes = {}
        # Prefer the smallest measured posting list. Popular tags, unknown
        # tags and requests without tag filters use the ordinary ANN index.
        tenant = self.identities[identity]['tenant_id']
        sparse = False
        if filters.get('tags_all') and any(r != 'fts' for r in routes):
            terms = (hashlib.sha256(tag.encode('utf-8')).hexdigest() for tag in filters['tags_all'])
            estimate, term = min((self.posting_sizes.get((tenant, term), math.inf), term) for term in terms)
            sparse = estimate <= min(self.quality['budgets'][r] for r in routes if r != 'fts')
            if sparse and len(routes) > 1:
                return self.sparse_fusion_plan(body, identity, term, audit_pred, audit_args)
            if sparse:
                route_ctes.append("""matching_ids AS (
                    SELECT DISTINCT i.doc_id FROM doc_tags i
                    WHERE i.tenant_id=%s AND i.tag_hash IN (%s,'*'))""")
                args.extend((tenant, term))
        rare = self.rare_acl_counts.get(identity) if not sparse else None
        acl_range = False
        if rare and rare[0] == self.access_signature(self.identities[identity]):
            budgets = [self.quality['budgets'][r] for r in routes if r != 'fts']
            acl_range = bool(budgets) and rare[1] <= min(budgets)
        for i, route in enumerate(routes):
            budget = int(self.quality['budgets'][route])
            weight = float(self.quality['weights'][route])
            if not 1 <= budget <= 10000 or not math.isfinite(weight) or weight < 0:
                raise AdapterError('invalid frozen route parameters')
            if route == 'fts':
                score = 'MATCH(d.title,d.description) AGAINST (%s IN NATURAL LANGUAGE MODE)'
                text = body.get('text')
                if not isinstance(text, str) or not text:
                    raise AdapterError('fts requires nonempty text', 400)
                # The optimizer extracts FTS scan candidates from boolean MATCH
                # predicates, not numeric comparisons of their relevance score.
                text_access = '/*+ INDEX(d idx_fts) */' if len(routes)>1 and not sparse else ''
                query = f'SELECT {text_access} d.tenant_id,d.doc_id,d.content_version,{score} AS distance FROM docs d WHERE {pred} AND {score} ORDER BY distance DESC,d.doc_id LIMIT {budget}'
                route_args = [text] + filter_args + [text]
                order = 'distance DESC,doc_id'
            else:
                col = 'text_vec' if route == 'text_text' else 'image_vec'
                vector = self.vector(body.get('image_vector' if route == 'image_image' else 'text_vector'))
                if sparse and len(routes) == 1 and float(f'{self.frozen_weight_sql(weight)}') / (60 + budget) >= sys.float_info.min:
                    # The posting's independently maintained metadata determines
                    # eligibility. The same PK probe that obtains the live
                    # vector also audits the candidate's version and access.
                    post_pred, post_args = self.predicate(identity, filters, 'p')
                    order_by = 'ORDER BY distance, doc_id'
                    rank = f'ROW_NUMBER() OVER({order_by})'
                    # The inner view computes the distance and independent audit
                    # on the very same PK lookup; it has no blocking ORDER/LIMIT.
                    # A single ordered window and LIMIT bound the real route.
                    statement = f"""SELECT tenant_id,doc_id,content_version,{self.frozen_weight_sql(weight)}/(60+{rank}) AS fusion_score,
                             legal,{rank}<={top_k} AS is_hit
                      FROM (
                      SELECT /*+ LEADING(p d) USE_NL(d) */ p.tenant_id,p.doc_id,p.content_version,
                          cosine_distance(d.{col},%s) AS distance,
                          IF(d.content_version=p.content_version AND ({audit_pred}),1,0) AS legal
                      FROM doc_tags p JOIN docs d ON d.tenant_id=p.tenant_id AND d.doc_id=p.doc_id
                      WHERE p.tenant_id=%s AND p.tag_hash IN (%s,'*')
                        AND {post_pred} AND d.{col} IS NOT NULL
                      ) scored {order_by} LIMIT {budget}"""
                    return statement, [vector] + audit_args + [tenant, term] + post_args
                if sparse:
                    # Rank the live posting by exact distance. All ACL, tag,
                    # version and non-null checks remain inside the query.
                    query = f"""SELECT /*+ LEADING(p d) USE_NL(d) */ d.tenant_id,d.doc_id,d.content_version,
                        cosine_distance(d.{col},%s) AS distance
                        FROM matching_ids p JOIN docs d ON d.tenant_id=%s AND d.doc_id=p.doc_id
                        WHERE {pred} AND d.{col} IS NOT NULL
                        ORDER BY distance,d.doc_id LIMIT {budget}"""
                    route_args = [vector, tenant] + filter_args
                elif acl_range:
                    query = f'''SELECT /*+ INDEX(d PRIMARY) */ d.tenant_id,d.doc_id,d.content_version,
                        cosine_distance(d.{col},%s) AS distance FROM docs d
                        WHERE {pred} AND d.{col} IS NOT NULL
                        ORDER BY distance,d.doc_id LIMIT {budget}'''
                    route_args = [vector] + filter_args
                else:
                    query = f'SELECT d.tenant_id,d.doc_id,d.content_version,cosine_distance(d.{col},%s) AS distance FROM docs d WHERE {pred} AND d.{col} IS NOT NULL ORDER BY cosine_distance(d.{col},%s) APPROXIMATE LIMIT {budget}'
                    route_args = [vector] + filter_args + [vector]
                order = 'distance,doc_id'
            # Equal SQL and bound values name the same candidate scan in this
            # snapshot. Each logical route still contributes its own rank weight.
            signature = (query, tuple(route_args))
            route_name = shared_routes.get(signature)
            if route_name is None:
                route_name = f'route_{i}'
                shared_routes[signature] = route_name
                route_ctes.append(f'{route_name} AS ({query})')
                args.extend(route_args)
            ranked_routes.append(f'SELECT tenant_id,doc_id,content_version,{self.frozen_weight_sql(weight)}/(60+ROW_NUMBER() OVER(ORDER BY {order})) AS contribution FROM {route_name}')
        # A single route reads distinct primary keys. Its RRF scores strictly
        # decrease with rank while the smallest score is a normal double.
        # Subnormal weights retain the general score/doc_id tie handling.
        if len(routes) == 1 and float(f'{self.frozen_weight_sql(weight)}') / (60 + budget) >= sys.float_info.min:
            # The independent audit joins against a unique PK. The window
            # rank and the final ordering can therefore share one ordering.
            fused = 'SELECT tenant_id,doc_id,content_version,distance FROM route_0'
            sort = 'f.distance DESC,f.doc_id' if routes[0] == 'fts' else 'f.distance,f.doc_id'
            rank = f'ROW_NUMBER() OVER(ORDER BY {sort})'
            score = f'{self.frozen_weight_sql(weight)}/(60+{rank})'
        else:
            ranks = ' UNION ALL '.join(ranked_routes)
            fused = f'SELECT tenant_id,doc_id,content_version,SUM(contribution) AS fusion_score FROM ({ranks}) ranked GROUP BY tenant_id,doc_id,content_version'
            score = 'f.fusion_score'
            sort = 'f.fusion_score DESC,f.doc_id'
            rank = f'ROW_NUMBER() OVER(ORDER BY {sort})'
        # Legality is independently rechecked against the same database snapshot.
        # Preserve bad rows for detection rather than silently filtering them out.
        # Sparse plans already read by posting, and a single ranker carries
        # its native order. Fused broad streams verify their union by PK.
        lookup = '/*+ LEADING(f d) USE_NL(d) INDEX(d PRIMARY) */' if len(routes)>1 and not sparse else ''
        statement = 'WITH ' + ','.join(route_ctes) + f'''
            SELECT {lookup} f.tenant_id,f.doc_id,f.content_version,{score} AS fusion_score,
                   IF(d.doc_id IS NOT NULL AND d.content_version=f.content_version AND ({audit_pred}),1,0) AS legal,
                   {rank} <= {top_k} AS is_hit
            FROM ({fused}) f LEFT JOIN docs d ON d.tenant_id=f.tenant_id AND d.doc_id=f.doc_id
            ORDER BY {sort}'''
        return statement, args + audit_args

    @staticmethod
    def fetch_search_rows(conn, statement, args):
        if not conn.client_flag & CLIENT.DEPRECATE_EOF:
            try:
                rows = execute_prepared_search(conn, statement, args)
            except (SearchProtocolError, AssertionError, IndexError, ValueError, TypeError,
                    decimal.InvalidOperation, struct.error):
                # Malformed/truncated frames leave uncertain stream position.
                # Quarantine the socket; sending another query on it is unsafe.
                if conn.open:
                    conn.close()
                raise
            if rows is not None:
                return rows
        with conn.cursor(pymysql.cursors.Cursor) as cursor:
            cursor.execute(statement, args)
            return cursor.fetchall()

    def live_search_rows(self, statement, args):
        # One read-only SELECT covers every route, rank and legality check.
        # Autocommit gives that statement one consistent snapshot. A failed
        # buffered read has neither changed the database nor returned a result.
        for attempt in range(2):
            try:
                with self.search_connection() as conn:
                    return self.fetch_search_rows(conn, statement, args)
            except pymysql.OperationalError as error:
                if attempt or error.args[0] not in (2006, 2013):
                    raise

    def search(self, body, identity):
        statement, args = self.search_sql(body, identity)
        checkpoint = body.get('checkpoint_token')
        if checkpoint:
            with self.snapshot_lock:
                saved = self.snapshots.get(checkpoint)
            if saved is None:
                raise AdapterError('unknown/expired checkpoint')
            with saved['lock']:
                if saved.get('closed') or time.monotonic() > saved['deadline']:
                    raise AdapterError('checkpoint expired')
                rows = self.fetch_search_rows(saved['conn'], statement, args)
            snapshot_id = checkpoint
        else:
            with self.live_slots:
                rows = self.live_search_rows(statement, args)
            snapshot_id = self.epoch + ':' + uuid.uuid4().hex
        candidates, hits = [], []
        violations = 0
        for tenant_id, doc_id, version, score, legal, is_hit in rows:
            candidate = dict(tenant_id=tenant_id, doc_id=doc_id, content_version=version)
            candidates.append(candidate)
            if is_hit:
                hits.append(dict(candidate, fusion_score=float(score)))
            violations += legal != 1
        record = dict(query_id=body.get('query_id'), identity=identity, snapshot_id=snapshot_id,
                      scenario=self.scenario, round=self.round, violations=violations, candidates=candidates)
        payload = encoded(record).encode('utf-8')
        with self.audit_lock:
            chain = hashlib.sha256(self.audit_chain.encode('ascii') + payload).hexdigest()
            # Append the final field to the same JSON object that was hashed.
            if self.audit_epoch != self.epoch or self.audit_stream is None:
                if self.audit_stream is not None:
                    self.audit_stream.close()
                self.audit_stream = (self.evidence / (self.epoch + '-audit.jsonl')).open('ab')
                self.audit_epoch = self.epoch
            self.audit_stream.write(payload[:-1] + b',"chain":"' + chain.encode('ascii') + b'"}\n')
            self.audit_stream.flush()
            self.audit_chain = chain
            self.audit_queries += 1
            self.audit_violations += violations
        if violations:
            raise AdapterError('snapshot authorization/version audit failed', 500)
        return dict(query_id=body.get('query_id'), snapshot_id=snapshot_id, model_version=self.version,
                    hits=hits, candidates=candidates, rerank_inputs=[])

    def tasks(self, conn, keys=None):
        statement = """SELECT COUNT(*) AS backlog,
          COUNT(CASE WHEN task.state=4 THEN 1 END) AS failed_task_count,
          COALESCE(MAX(TIMESTAMPDIFF(MICROSECOND,task.gmt_create,UTC_TIMESTAMP(6)))/1000000,0) AS oldest_task_age_seconds
          FROM oceanbase.__all_ai_column_task task
          JOIN oceanbase.__all_table t ON task.table_id=t.table_id
          JOIN oceanbase.__all_database d ON d.database_id=t.database_id
          WHERE d.database_name=%s AND t.table_name='docs' """
        args = [self.database]
        if keys is not None:
            if not keys:
                statement += ' AND 1=0'
            else:
                statement += ' AND task.rowkey_predicate IN (' + ','.join('%s' for _ in keys) + ')'
                # This matches append_ai_rowkey_predicate for this fixed BIGINT
                # primary key. load_base validates the encoding before commit.
                args.extend('`tenant_id` = %d AND `doc_id` = %d' % tuple(key) for key in keys)
        return self.sql(conn, statement, args)[0]

    @staticmethod
    def plan_scans(plan):
        # Read only operator-table rows, never hint/output text.
        for row in plan:
            for value in row.values():
                for line in str(value).splitlines():
                    columns = line.split('|')
                    if len(columns) >= 4 and columns[1].strip().isdigit():
                        operator = columns[2].strip().lstrip('└├─│ ').removeprefix('DISTRIBUTED ')
                        yield operator, columns[3].strip()

    @classmethod
    def plan_uses_index(cls, plan, index, operator):
        return any(operator in op and '(' + index + ')' in name
                   for op, name in cls.plan_scans(plan))

    @classmethod
    def plan_uses_vector_post_filter(cls, plan, alias):
        # Adaptive post-filter scans print only the table alias in NAME. Do not
        # accept PRE-FILTER/UNCHOSEN plans or ordinary TABLE GET/SCAN here.
        allowed = {'VECTOR INDEX ADAPTIVE SCAN (POST-ITERATIVE-FILTER)',
                   'VECTOR INDEX ADAPTIVE SCAN (POST-FILTER)',
                   'VECTOR INDEX POST-ITERATIVE-FILTER SCAN'}
        return any(op in allowed and name == alias for op, name in cls.plan_scans(plan))

    @staticmethod
    def unfiltered_vector_probe(col):
        return f'SELECT /*+ INDEX(d idx_{col}) */ d.tenant_id,d.doc_id FROM docs d ORDER BY cosine_distance({col},%s) APPROXIMATE LIMIT 10'

    @staticmethod
    def fulltext_readiness_probe():
        # A PK predicate can turn MATCH into a functional lookup on TABLE GET.
        # Retrieve matching keys through FTS, then check the target composite key.
        # extract_scan_match_expr_candidates requires T_OP_BOOL(MATCH). A >0
        # comparison instead produces a table scan with functional lookup.
        return 'SELECT /*+ INDEX(d idx_fts) */ d.tenant_id,d.doc_id FROM docs d WHERE MATCH(title,description) AGAINST (%s IN NATURAL LANGUAGE MODE)'

    def save_plan_failure(self, label, statement, params, plan):
        path = self.evidence / 'index-plan-failure.json'
        path.write_text(encoded(dict(label=label, sql=statement, parameters=params, plan=plan)))
        return path

    def diagnose_indexes(self):
        """Read existing tables/plans only; do not run destructive preflight."""
        reports = []
        with self.connection() as conn:
            rows = self.sql(conn, 'SELECT tenant_id,doc_id,title,description,text_vec,image_vec FROM docs ORDER BY tenant_id,doc_id LIMIT 1')
            if not rows:
                raise AdapterError('no existing row for index diagnostics')
            row = rows[0]
            probes = []
            for col in ('text_vec', 'image_vec'):
                if row[col] is None:
                    continue
                vector = self.vector(row[col])
                probes.append((col + '_point_filter',
                    f'SELECT /*+ INDEX(d idx_{col}) */ d.doc_id FROM docs d WHERE tenant_id=%s AND doc_id=%s ORDER BY cosine_distance({col},%s) APPROXIMATE LIMIT 1',
                    (row['tenant_id'], row['doc_id'], vector)))
                probes.append((col + '_unfiltered',
                    self.unfiltered_vector_probe(col),
                    (vector,)))
            text = (row['title'] or '') + '\n' + (row['description'] or '')
            probes.append(('fts_point_filter',
                'SELECT /*+ INDEX(d idx_fts) */ d.doc_id FROM docs d WHERE MATCH(title,description) AGAINST (%s IN NATURAL LANGUAGE MODE)>0 AND tenant_id=%s AND doc_id=%s',
                (text,row['tenant_id'],row['doc_id'])))
            probes.append(('fts_unfiltered',self.fulltext_readiness_probe(),(text,)))
            for label, statement, params in probes:
                record = dict(label=label, sql=statement, parameters=params)
                try:
                    record['plan'] = self.sql(conn, 'EXPLAIN ' + statement, params)
                    record['rows'] = self.sql(conn, statement, params)
                except pymysql.MySQLError as exc:
                    record['error'] = str(exc)
                reports.append(record)
        path = self.evidence / 'index-diagnostics.json'
        path.write_text(json.dumps(reports, ensure_ascii=False, allow_nan=False, indent=2))
        return path

    def ready_rows(self, conn, keys=None, indexes=True, deadline=None):
        where, args = '', []
        if keys is not None:
            if not keys:
                return True
            where = ' WHERE ' + ' OR '.join('(tenant_id=%s AND doc_id=%s)' for _ in keys)
            args = [v for key in keys for v in key]
        rows = self.sql(conn, '''SELECT tenant_id,doc_id,title,description,image_uri,text_vec,image_vec FROM docs''' + where, args)
        verified_vector_indexes = set()
        visible_fulltext_keys = set()
        for row in rows:
            if deadline is not None and time.monotonic() >= deadline:
                raise AdapterError('readiness deadline exceeded',504)
            if (row['title'] or row['description']) and row['text_vec'] is None:
                return False
            if row['image_uri'] and row['image_vec'] is None:
                return False
            if indexes:
                for col in ('text_vec', 'image_vec'):
                    if row[col] is not None:
                        vector = self.vector(row[col])
                        if col not in verified_vector_indexes:
                            probe = self.unfiltered_vector_probe(col)
                            plan = self.sql(conn, 'EXPLAIN ' + probe, (vector,))
                            if not self.plan_uses_index(plan, 'idx_' + col, 'VECTOR INDEX'):
                                path = self.save_plan_failure(col + '_unfiltered', probe, (vector,), plan)
                                raise AdapterError('named ANN index probe failed; plan saved to ' + str(path))
                            if not self.sql(conn, probe, (vector,)):
                                return False
                            verified_vector_indexes.add(col)
                        # With the named index verified in this snapshot, allow
                        # the optimizer's alias-only adaptive post-filter plan.
                        # Still execute the point probe and check its result.
                        probe = f'SELECT /*+ INDEX(d idx_{col}) */ d.doc_id FROM docs d WHERE tenant_id=%s AND doc_id=%s ORDER BY cosine_distance({col},%s) APPROXIMATE LIMIT 1'
                        params = (row['tenant_id'], row['doc_id'], vector)
                        plan = self.sql(conn, 'EXPLAIN ' + probe, params)
                        if not (self.plan_uses_index(plan,'idx_'+col,'VECTOR INDEX')
                                or self.plan_uses_vector_post_filter(plan,'d')):
                            path = self.save_plan_failure(col, probe, params, plan)
                            raise AdapterError('readiness probe did not use ANN index ' + col + '; plan saved to ' + str(path))
                        found = self.sql(conn, probe, params)
                        if not any(hit['doc_id'] == row['doc_id'] for hit in found):
                            return False
                text = (row['title'] or '') + '\n' + (row['description'] or '')
                key = (row['tenant_id'],row['doc_id'])
                if text.strip() and key not in visible_fulltext_keys:
                    probe = self.fulltext_readiness_probe()
                    params = (text,)
                    plan = self.sql(conn,'EXPLAIN '+probe,params)
                    if not self.plan_uses_index(plan,'idx_fts','TEXT RETRIEVAL SCAN'):
                        path = self.save_plan_failure('fts', probe, params, plan)
                        raise AdapterError('readiness probe did not use full-text index; plan saved to ' + str(path))
                    hits = self.sql(conn,probe,params)
                    # Reuse only keys actually retrieved through FTS during this
                    # readiness call/snapshot; never cache across transactions.
                    visible_fulltext_keys.update((hit['tenant_id'],hit['doc_id']) for hit in hits)
                    if key not in visible_fulltext_keys:
                        return False
        return True

    def wait_for_ready_snapshot(self, conn, deadline, indexes=True):
        while time.monotonic() < deadline:
            self.snapshot(conn)
            tasks = self.tasks(conn)
            if tasks['failed_task_count']:
                raise AdapterError('database AI tasks failed; inspect __all_ai_column_task.last_error_code')
            if tasks['backlog'] == 0:
                if self.ready_rows(conn, indexes=indexes, deadline=deadline):
                    return
                if not indexes:
                    raise AdapterError('AI task queue drained but required vectors are NULL; '
                                       'AI evaluation may have exhausted retries. Inspect Mock audit and database AI worker logs')
            conn.rollback()
            time.sleep(.1)
        raise AdapterError('AI/index readiness timeout', 504)

    def await_all(self, timeout, indexes=True):
        deadline = time.monotonic() + timeout
        with self.connection() as conn:
            self.wait_for_ready_snapshot(conn, deadline, indexes)
            conn.rollback()

    def mock_health(self):
        # This is a health probe only. Embedding requests remain in the database.
        url = self.config['mock_url'].rstrip('/') + '/health'
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(url, timeout=5) as response:
            health = json.loads(response.read(65536))
        if health.get('status') != 'ok' or health.get('dimension') != 4:
            raise AdapterError('Mock AI health/dimension mismatch; expected dimension 4')
        return health

    def diagnose_readiness(self):
        """Bounded read-only evidence; preserve errors even if one probe fails."""
        report = dict(time=dt.datetime.now(dt.timezone.utc).isoformat())
        try:
            report['mock_health'] = self.mock_health()
        except Exception as exc:
            report['mock_health_error'] = str(exc)
        probes = {
            'tasks': ('''SELECT task.column_id,task.state,task.retry_count,
                task.last_error_code,task.last_error_message,task.rowkey_predicate
                FROM oceanbase.__all_ai_column_task task
                JOIN oceanbase.__all_table t ON task.table_id=t.table_id
                JOIN oceanbase.__all_database d ON d.database_id=t.database_id
                WHERE d.database_name=%s AND t.table_name='docs' LIMIT 20''', (self.database,)),
            'missing_vectors': ('''SELECT tenant_id,doc_id,
                text_vec IS NULL AS text_missing,image_vec IS NULL AS image_missing
                FROM docs WHERE ((COALESCE(title,'')<>'' OR COALESCE(description,'')<>'') AND text_vec IS NULL)
                OR (COALESCE(image_uri,'')<>'' AND image_vec IS NULL) LIMIT 20''', ()),
        }
        try:
            with self.connection() as conn:
                report['queue'] = self.tasks(conn)
                report['queue']['oldest_task_age_seconds'] = float(report['queue']['oldest_task_age_seconds'])
                for name, (statement, params) in probes.items():
                    try:
                        report[name] = self.sql(conn, statement, params)
                    except Exception as exc:
                        report[name + '_error'] = str(exc)
        except Exception as exc:
            report['database_error'] = str(exc)
        path = self.evidence / 'readiness-diagnostics.json'
        path.write_text(encoded(report))
        return path

    def schema(self):
        with self.connection(False) as conn:
            exists = self.sql(conn, 'SELECT SCHEMA_NAME FROM information_schema.SCHEMATA WHERE SCHEMA_NAME=%s', (self.database,))
            if exists:
                marker = self.sql(conn, f'SELECT owner FROM {self.database}.adapter_owner')
                if marker != [{'owner':'multimodal-throughput-v1'}]:
                    raise AdapterError('refusing to reuse an unowned database')
            else:
                self.sql(conn, f'CREATE DATABASE {self.database}')
                self.sql(conn, f'CREATE TABLE {self.database}.adapter_owner(owner VARCHAR(64) PRIMARY KEY)')
                self.sql(conn, f"INSERT INTO {self.database}.adapter_owner VALUES('multimodal-throughput-v1')")
        with self.connection() as conn:
            self.sql(conn, 'DROP TABLE IF EXISTS docs')
            self.sql(conn, 'DROP TABLE IF EXISTS doc_tags')
            self.sql(conn, 'DROP TABLE IF EXISTS events')
            self.sql(conn, 'DROP TABLE IF EXISTS generations')
            for proc, name, absent in [('DROP_AI_MODEL_ENDPOINT', self.endpoint, 11112), ('DROP_AI_MODEL', self.model, 11118)]:
                try:
                    self.sql(conn, f'CALL DBMS_AI_SERVICE.{proc}(%s)', (name,))
                except pymysql.MySQLError as exc:
                    if exc.args[0] != absent:
                        raise
            self.sql(conn, 'CALL DBMS_AI_SERVICE.CREATE_AI_MODEL(%s,%s)',
                     (self.model, encoded(dict(type='dense_embedding', model_name=self.version))))
            self.sql(conn, 'CALL DBMS_AI_SERVICE.CREATE_AI_MODEL_ENDPOINT(%s,%s)',
                     (self.endpoint, encoded(dict(ai_model_name=self.model, provider='openai',
                     access_key='local-fixture', request_model_name=self.version,
                     url=self.config['mock_url'].rstrip('/') + '/v1/embeddings'))))
            self.sql(conn, f'''CREATE TABLE docs(
              tenant_id BIGINT NOT NULL,doc_id BIGINT NOT NULL,title VARCHAR(2048),description TEXT,
              image_uri VARCHAR(4096),image_revision BIGINT,tags JSON NOT NULL,created_at DATETIME(6),
              visibility VARCHAR(16) NOT NULL,allowed_principals JSON NOT NULL,content_version BIGINT NOT NULL,
              text_vec VECTOR({self.dimension}) AI COLUMN(AI_EMBED('{self.model}',
                NULLIF(CONCAT(COALESCE(title,''),'\\n',COALESCE(description,'')),'\\n'),{self.dimension}))
                WITH(sync_mode='async',max_retries=3),
              image_vec VECTOR({self.dimension}) AI COLUMN(AI_EMBED('{self.model}',
                JSON_OBJECT('type','image_uri','image_uri',NULLIF(image_uri,''),'image_revision',image_revision),{self.dimension}))
                WITH(sync_mode='async',max_retries=3),PRIMARY KEY(tenant_id,doc_id))''')
            self.sql(conn, '''CREATE TABLE doc_tags(
              tenant_id BIGINT NOT NULL,tag_hash VARCHAR(64) COLLATE utf8mb4_bin NOT NULL,doc_id BIGINT NOT NULL,
              content_version BIGINT NOT NULL,visibility VARCHAR(16) NOT NULL,
              allowed_principals JSON NOT NULL,tags JSON NOT NULL,created_at DATETIME(6),
              PRIMARY KEY(tenant_id,tag_hash,doc_id),KEY by_document(tenant_id,doc_id))''')
            self.sql(conn, 'CREATE TABLE generations(tenant_id BIGINT,doc_id BIGINT,generation BIGINT NOT NULL,deleted BOOL NOT NULL,PRIMARY KEY(tenant_id,doc_id))')
            self.sql(conn, '''CREATE TABLE events(version BIGINT AUTO_INCREMENT PRIMARY KEY,
              identity_name VARCHAR(32) NOT NULL,request_id VARCHAR(256) NOT NULL,
              digest VARCHAR(64) NOT NULL,token VARCHAR(96) NOT NULL,versions JSON,
              UNIQUE KEY request_key(identity_name,request_id),UNIQUE KEY token_key(token))''')

    @staticmethod
    def tag_projection(bulk=False):
        source = 'd' if bulk else 'NEW'
        joined = 'docs d, ' if bulk else ''
        # One business row is represented either by its distinct string hashes
        # or by exactly one wildcard. The unnest is capped at 16 elements even
        # during rebuilds; arbitrarily nested/long arrays retain full semantics
        # through JSON_CONTAINS on the covered metadata and the base-row audit.
        bounded = (f"IF(JSON_TYPE({source}.tags)='ARRAY' AND JSON_LENGTH({source}.tags)<=16,"
                   f"{source}.tags,JSON_ARRAY(0))")
        partition = f'PARTITION BY {source}.tenant_id,{source}.doc_id' if bulk else ''
        return f"""SELECT DISTINCT tenant_id,IF(has_other=1,'*',term) AS tag_hash,doc_id
            FROM (SELECT {source}.tenant_id AS tenant_id,{source}.doc_id AS doc_id,
                    MAX(IF(JSON_TYPE(j.item)='STRING',0,1)) OVER ({partition}) AS has_other,
                    CASE WHEN JSON_TYPE(j.item)='STRING' THEN SHA2(JSON_UNQUOTE(j.item),256) END AS term
                  FROM {joined}JSON_TABLE({bounded},'$[*]' COLUMNS(item JSON PATH '$')) j) entries"""

    def build_tag_index(self, conn):
        columns = 'content_version,visibility,allowed_principals,tags,created_at'
        def metadata(alias):
            return ','.join(f'{alias}.{name}' for name in columns.split(','))
        add_tags = f"""INSERT INTO doc_tags(tenant_id,tag_hash,doc_id,{columns})
            SELECT p.tenant_id,p.tag_hash,p.doc_id,{metadata('NEW')}
            FROM ({self.tag_projection()}) p"""
        remove_tags = 'DELETE FROM doc_tags WHERE tenant_id=OLD.tenant_id AND doc_id=OLD.doc_id'
        self.sql(conn, 'CREATE TRIGGER doc_tags_insert AFTER INSERT ON docs FOR EACH ROW ' + add_tags)
        self.sql(conn, 'CREATE TRIGGER doc_tags_delete AFTER DELETE ON docs FOR EACH ROW ' + remove_tags)
        self.sql(conn, f'''CREATE TRIGGER doc_tags_update AFTER UPDATE ON docs FOR EACH ROW
          BEGIN
            IF NEW.tenant_id<>OLD.tenant_id OR NEW.doc_id<>OLD.doc_id
               OR NEW.content_version<>OLD.content_version
               OR NOT (NEW.created_at<=>OLD.created_at)
               OR NOT (CAST(NEW.visibility AS BINARY)<=>CAST(OLD.visibility AS BINARY))
               OR NOT (CAST(NEW.allowed_principals AS BINARY)<=>CAST(OLD.allowed_principals AS BINARY))
               OR NOT (CAST(NEW.tags AS BINARY)<=>CAST(OLD.tags AS BINARY)) THEN
              {remove_tags}; {add_tags};
            END IF;
          END''')
        # Install maintenance before the initial scan. Reset holds the write
        # lock until all indexes are built and the data becomes searchable.
        self.sql(conn, f'''INSERT INTO doc_tags(tenant_id,tag_hash,doc_id,{columns})
            SELECT p.tenant_id,p.tag_hash,p.doc_id,{metadata('d')} FROM ({self.tag_projection(bulk=True)}) p
            JOIN docs d ON d.tenant_id=p.tenant_id AND d.doc_id=p.doc_id
            ON DUPLICATE KEY UPDATE doc_id=VALUES(doc_id)''')

    def indexes(self):
        with self.connection() as conn:
            for col in ('text_vec','image_vec'):
                self.sql(conn, f'CREATE VECTOR INDEX idx_{col} ON docs({col}) WITH(distance=cosine,type=hnsw,lib=vsag,m=16,ef_construction=200,ef_search=200)')
            self.sql(conn, 'CREATE FULLTEXT INDEX idx_fts ON docs(title,description) WITH PARSER ngram')
            self.build_tag_index(conn)
            # This bounded catalogue is an optimizer statistic, never a source
            # of IDs or membership. The posting lookup itself reads the current
            # query snapshot; later changes affect results immediately.
            limit = max(self.quality['budgets'].values())
            sizes = self.sql(conn, """SELECT tenant_id,tag_hash,COUNT(*) AS n
                FROM doc_tags GROUP BY tenant_id,tag_hash HAVING COUNT(*)<=%s
                ORDER BY n, tenant_id,tag_hash LIMIT 8192""", (limit,))
            self.posting_sizes = {(r['tenant_id'],r['tag_hash']):r['n'] for r in sizes}
            self.measure_rare_acls(conn)

    def load_base(self, count=None):
        path = self.checked_file('base/documents.jsonl', self.checksum)
        with self.connection() as conn:
            self.sql(conn, 'SET SESSION enable_file_sql=ON')
            self.sql(conn, 'START TRANSACTION')
            try:
                # Explicit projection prevents accidental import of derived fields.
                limit = '' if count is None else ' LIMIT %d' % count
                self.sql(conn, '''INSERT INTO docs(tenant_id,doc_id,title,description,image_uri,image_revision,tags,created_at,visibility,allowed_principals,content_version)
                  SELECT tenant_id,doc_id,title,description,image_uri,image_revision,tags,
                  CAST(REPLACE(REPLACE(created_at,'T',' '),'Z','') AS DATETIME),visibility,allowed_principals,1
                  FROM read_json(%s,format='newline_delimited')''' + limit, (str(path),))
                count_tasks = self.tasks(conn)['backlog']
                mapped = self.sql(conn, """SELECT COUNT(*) AS n
                  FROM oceanbase.__all_ai_column_task task
                  JOIN oceanbase.__all_table t ON task.table_id=t.table_id
                  JOIN oceanbase.__all_database db ON db.database_id=t.database_id
                  JOIN docs d ON task.rowkey_predicate=CONCAT('`tenant_id` = ',d.tenant_id,' AND `doc_id` = ',d.doc_id)
                  WHERE db.database_name=%s AND t.table_name='docs'""", (self.database,))[0]['n']
                count_rows = self.sql(conn,'SELECT COUNT(*) AS n FROM docs')[0]['n']
                if mapped != count_tasks or count_tasks != 2*count_rows:
                    raise AdapterError('AI task rowkey encoding/count does not match registered schema')
                self.sql(conn, 'INSERT INTO generations SELECT tenant_id,doc_id,content_version,0 FROM docs')
                conn.commit()
            except Exception:
                conn.rollback()
                raise

    def close_snapshots(self):
        with self.snapshot_lock:
            old, self.snapshots = self.snapshots, {}
        for saved in old.values():
            with saved['lock']:
                saved['closed'] = True
                saved['manager'].__exit__(None, None, None)

    def reap_snapshots(self):
        with self.snapshot_lock:
            expired = [token for token, saved in self.snapshots.items()
                       if time.monotonic() > saved['deadline']]
            saved_items = [self.snapshots.pop(token) for token in expired]
        for saved in saved_items:
            with saved['lock']:
                saved['closed'] = True
                saved['manager'].__exit__(None, None, None)

    def reset(self, body, identity):
        if body.get('dataset_checksum') != self.checksum or body.get('model_version') != self.version or body.get('mock_url') != self.config['mock_url']:
            raise AdapterError('reset must use the registered dataset/model/mock', 400)
        if body.get('scenario') not in self.manifest['scenarios'] or type(body.get('round')) is not int:
            raise AdapterError('invalid scenario/round', 400)
        began = time.monotonic()
        self.usable = False
        self.close_snapshots()
        self.close_idle_readers()
        self.epoch = uuid.uuid4().hex
        self.scenario, self.round = body['scenario'], body['round']
        self.schema()
        self.load_base()
        self.await_all(max(0,began+self.manifest['build_timeout_seconds']-time.monotonic()), indexes=False)
        self.indexes()
        self.await_all(max(0,began+self.manifest['build_timeout_seconds']-time.monotonic()))
        with self.audit_lock:
            self.audit_queries = self.audit_violations = 0
            self.audit_chain = '0' * 64
        result = dict(status='READY', dataset_checksum=self.checksum, preparation_seconds=time.monotonic()-began,
                      resource_boundary=self.resources(), parameters=self.quality, epoch=self.epoch,
                      database_cpu_affinity=sorted(os.sched_getaffinity(self.db_pid)),
                      database_cgroup=Path('/proc/%d/cgroup' % self.db_pid).read_text(),
                      database_limits=Path('/proc/%d/limits' % self.db_pid).read_text())
        (self.evidence / (self.epoch + '-reset.json')).write_text(encoded(result))
        self.usable = True
        return result

    def field_value(self, key, value):
        if key in ('tags','allowed_principals'):
            if not isinstance(value, list) or any(not isinstance(x, str) for x in value):
                raise AdapterError('invalid list field', 400)
            return encoded(value)
        if key == 'created_at':
            return utc(value).replace(tzinfo=None)
        if key == 'visibility' and value not in ('public','private'):
            raise AdapterError('invalid visibility', 400)
        if key == 'image_revision' and value is not None and (type(value) is not int or value < 0):
            raise AdapterError('invalid image_revision', 400)
        return value

    def lock_business_row(self, conn, key, columns, values):
        # Evaluate changes in the same locking read that serializes the upsert.
        # Bind JSON as a parsed document and compare canonical bytes. Ordinary
        # string collation can otherwise fold case or ignore trailing spaces.
        different = []
        for name in columns:
            field = f'`{name}`'
            if name in ('tags', 'allowed_principals'):
                stored = f'CAST(CAST({field} AS CHAR) AS BINARY)'
                incoming = "CAST(CAST(JSON_EXTRACT(%s,'$') AS CHAR) AS BINARY)"
            elif name in ('title', 'description', 'image_uri', 'visibility'):
                stored, incoming = f'CAST({field} AS BINARY)', 'CAST(%s AS BINARY)'
            else:
                stored, incoming = field, '%s'
            different.append(f'NOT ({stored} <=> {incoming})')
        changed = ' OR '.join(different) or '0'
        return self.sql(conn, f'SELECT content_version,({changed}) AS changed FROM docs '
                        'WHERE tenant_id=%s AND doc_id=%s FOR UPDATE', values + list(key))

    def mutate(self, operation, body, identity):
        who = self.identities[identity]
        if identity == 'admin':
            raise AdapterError('admin writes are not tenant writes', 403)
        request_id = body.get('request_id')
        if not isinstance(request_id, str) or not 1 <= len(request_id) <= 256:
            raise AdapterError('request_id required', 400)
        digest = fingerprint([operation, body])
        # File batches use batch_id for idempotency, independent of HTTP request ID.
        event_id = 'batch:' + str(body['batch_id']) if operation == 'import_batch' else request_id
        if len(event_id) > 256:
            raise AdapterError('batch_id too long', 400)
        if operation == 'import_batch':
            digest = fingerprint([operation, {k:v for k,v in body.items() if k != 'request_id'}])
        # File SQL changes a session variable and keeps a dedicated connection.
        manager = self.connection() if operation == 'import_batch' else self.search_connection(check_alive=True)
        with self.write_lock, manager as conn:
            self.sql(conn, 'START TRANSACTION')
            try:
                old = self.sql(conn, 'SELECT token,digest FROM events WHERE identity_name=%s AND request_id=%s', (identity,event_id))
                if old:
                    if old[0]['digest'] != digest:
                        raise AdapterError('idempotency key reused for different content')
                    conn.rollback()
                    return dict(commit_token=old[0]['token'])
                token = self.epoch + ':' + uuid.uuid4().hex
                self.sql(conn, 'INSERT INTO events(identity_name,request_id,digest,token) VALUES(%s,%s,%s,%s)', (identity,event_id,digest,token))
                version = self.sql(conn, 'SELECT LAST_INSERT_ID() AS v')[0]['v'] + 1
                if operation == 'import_batch':
                    if body.get('format') != 'csv':
                        raise AdapterError('only registered CSV batches are accepted', 400)
                    path = self.checked_file(body['file'], body['sha256'])
                    self.sql(conn, 'SET SESSION enable_file_sql=ON')
                    # Reject cross-tenant contents instead of silently dropping them.
                    bad = self.sql(conn, 'SELECT COUNT(*) AS n FROM read_csv(%s) WHERE tenant_id<>%s OR tenant_id IS NULL', (str(path),who['tenant_id']))[0]['n']
                    if bad:
                        raise AdapterError('batch contains another tenant', 403)
                    keys = self.sql(conn, 'SELECT tenant_id,doc_id FROM read_csv(%s)', (str(path),))
                    self.sql(conn, '''INSERT INTO docs(tenant_id,doc_id,title,description,image_uri,image_revision,tags,created_at,visibility,allowed_principals,content_version)
                      SELECT tenant_id,doc_id,title,description,image_uri,image_revision,tags,
                      CAST(REPLACE(REPLACE(created_at,'T',' '),'Z','') AS DATETIME),visibility,allowed_principals,%s FROM read_csv(%s)''', (version,str(path)))
                else:
                    if type(body.get('doc_id')) is not int or set(body) - set(FIELDS) - {'request_id','doc_id'}:
                        raise AdapterError('invalid write fields', 400)
                    keys = [dict(tenant_id=who['tenant_id'],doc_id=body['doc_id'])]
                    pk = (who['tenant_id'],body['doc_id'])
                    if operation == 'delete':
                        if set(body) - {'request_id','doc_id'}:
                            raise AdapterError('delete accepts only doc_id/request_id',400)
                        self.sql(conn, 'DELETE FROM docs WHERE tenant_id=%s AND doc_id=%s', pk)
                    else:
                        columns = [k for k in FIELDS if k in body]
                        vals = [self.field_value(k,body[k]) for k in columns]
                        existing = self.lock_business_row(conn, pk, columns, vals)
                        if existing:
                            if existing[0]['changed']:
                                new_version = max(version, existing[0]['content_version'] + 1)
                                assignments = ','.join('`%s`=%%s' % k for k in columns)
                                self.sql(conn, f'UPDATE docs SET content_version=%s,{assignments} WHERE tenant_id=%s AND doc_id=%s',
                                         [new_version]+vals+list(pk))
                        else:
                            if set(columns) != set(FIELDS):
                                raise AdapterError('new rows require all business fields', 400)
                            names = ','.join(columns)
                            self.sql(conn, f'INSERT INTO docs(tenant_id,doc_id,content_version,{names}) VALUES(' + ','.join(['%s']*(3+len(columns))) + ')', list(pk)+[version]+vals)
                versions = []
                for key in keys:
                    current = self.sql(conn, 'SELECT content_version FROM docs WHERE tenant_id=%s AND doc_id=%s', (key['tenant_id'],key['doc_id']))
                    generation = current[0]['content_version'] if current else version
                    self.sql(conn, 'INSERT INTO generations VALUES(%s,%s,%s,%s) ON DUPLICATE KEY UPDATE generation=VALUES(generation),deleted=VALUES(deleted)',
                             (key['tenant_id'],key['doc_id'],generation,not bool(current)))
                    versions.append(dict(**key,version=generation,deleted=not bool(current)))
                self.sql(conn, 'UPDATE events SET versions=%s WHERE token=%s', (encoded(versions),token))
                conn.commit()
                return dict(commit_token=token)
            except Exception:
                conn.rollback()
                raise

    def event(self, conn, token, identity):
        if not isinstance(token, str) or not token.startswith(self.epoch + ':'):
            raise AdapterError('unknown commit generation')
        rows = self.sql(conn, 'SELECT identity_name,versions FROM events WHERE token=%s', (token,))
        if not rows or (identity != 'admin' and rows[0]['identity_name'] != identity):
            raise AdapterError('unknown commit token', 403)
        return json.loads(rows[0]['versions'])

    def wait_ready(self, body, identity):
        deadline = time.monotonic() + self.timeout(body)
        with self.search_connection(check_alive=True) as conn:
            versions = self.event(conn, body['commit_token'], identity)
            while time.monotonic() < deadline:
                self.snapshot(conn)
                try:
                    for key in versions:
                        row = self.sql(conn, 'SELECT generation,deleted FROM generations WHERE tenant_id=%s AND doc_id=%s', (key['tenant_id'],key['doc_id']))
                        if not row or row[0]['generation'] != key['version'] or bool(row[0]['deleted']) != key['deleted']:
                            return dict(status='SUPERSEDED')
                    tasks = self.tasks(conn, [(k['tenant_id'],k['doc_id']) for k in versions])
                    if tasks['failed_task_count']:
                        return dict(status='FAILED',reason='database AI task failure')
                    if tasks['backlog'] == 0 and self.ready_rows(conn, [(k['tenant_id'],k['doc_id']) for k in versions], deadline=deadline):
                        return dict(status='READY')
                finally:
                    conn.rollback()
                time.sleep(.05)
        return dict(status='TIMEOUT')

    @staticmethod
    def timeout(body):
        value = float(body.get('timeout_seconds', 30))
        if not math.isfinite(value) or not 0 < value <= 1800:
            raise AdapterError('invalid timeout', 400)
        return value

    def checkpoint(self, body, identity):
        deadline=time.monotonic()+self.timeout(body)
        with self.write_lock:
            with self.search_connection(check_alive=True) as conn:
                for token in body['commit_tokens']:
                    self.event(conn, token, identity)
            manager = self.connection()
            conn = manager.__enter__()
            try:
                # Pin the very snapshot whose rows and indexes we verified.
                self.wait_for_ready_snapshot(conn, deadline)
                self.close_snapshots()
            except Exception:
                manager.__exit__(None,None,None)
                raise
            token = self.epoch + ':snapshot:' + uuid.uuid4().hex
            with self.snapshot_lock:
                self.snapshots[token] = dict(conn=conn, manager=manager, lock=threading.Lock(),
                    deadline=time.monotonic()+self.config.get('snapshot_seconds',1200))
            return dict(status='READY',snapshot_id=token)

    def read_rows(self, body, identity):
        token = body['checkpoint_token']
        with self.snapshot_lock:
            saved = self.snapshots.get(token)
        if saved is None or time.monotonic() > saved['deadline']:
            raise AdapterError('unknown/expired checkpoint')
        limit = body.get('limit',256)
        if type(limit) is not int or not 1 <= limit <= 256:
            raise AdapterError('invalid page size',400)
        cursor = body.get('cursor')
        where, args = '', []
        if cursor is not None:
            if not isinstance(cursor,list) or len(cursor)!=2 or any(type(x) is not int for x in cursor):
                raise AdapterError('invalid cursor',400)
            where=' WHERE (tenant_id>%s OR (tenant_id=%s AND doc_id>%s))'
            args=[cursor[0],cursor[0],cursor[1]]
        with saved['lock']:
            if saved.get('closed') or time.monotonic() > saved['deadline']:
                raise AdapterError('checkpoint expired')
            rows = self.sql(saved['conn'], 'SELECT tenant_id,doc_id,' + ','.join(FIELDS) + ',content_version FROM docs'+where+f' ORDER BY tenant_id,doc_id LIMIT {limit+1}', args)
        more = len(rows)>limit
        rows=rows[:limit]
        for row in rows:
            row['created_at']=utc(row['created_at']).isoformat().replace('+00:00','Z')
            for field in ('tags','allowed_principals'):
                row[field]=json.loads(row[field])
        return dict(snapshot_id=token,rows=rows,next_cursor=[rows[-1]['tenant_id'],rows[-1]['doc_id']] if more else None)

    def verify_listener(self):
        sockets = set()
        for entry in Path('/proc/%d/fd' % self.db_pid).iterdir():
            try:
                target = os.readlink(entry)
            except FileNotFoundError:
                continue
            if target.startswith('socket:['):
                sockets.add(target[8:-1])
        port = int(self.dsn.get('port',3306))
        for filename in ('tcp','tcp6'):
            path = Path('/proc/%d/net/%s' % (self.db_pid,filename))
            if not path.exists():
                continue
            for line in path.read_text().splitlines()[1:]:
                fields = line.split()
                if fields[3] == '0A' and int(fields[1].split(':')[1],16) == port and fields[9] in sockets:
                    return
        raise ValueError('database PID does not own the configured SQL listening port')

    @staticmethod
    def proc_stat(pid):
        data = Path('/proc/%d/stat' % pid).read_text().rsplit(')',1)[1].split()
        return int(data[1]), int(data[19])  # ppid and process start tick

    def resources(self):
        if self.proc_stat(self.db_pid)[1] != self.db_start:
            raise AdapterError('database process changed; restart adapter')
        processes = {}
        for entry in Path('/proc').iterdir():
            if entry.name.isdecimal():
                try:
                    processes[int(entry.name)] = self.proc_stat(int(entry.name))[0]
                except (FileNotFoundError, ProcessLookupError):
                    pass
        roots = {self.db_pid, os.getpid()}
        selected = set(roots)
        while True:
            expanded = selected | {pid for pid,ppid in processes.items() if ppid in selected}
            if expanded == selected:
                break
            selected = expanded
        rss = read = write = 0
        for pid in selected:
            try:
                rss += int(Path('/proc/%d/statm' % pid).read_text().split()[1]) * os.sysconf('SC_PAGE_SIZE')
                io = dict(line.split(':',1) for line in Path('/proc/%d/io' % pid).read_text().splitlines())
                read += int(io['read_bytes']); write += int(io['write_bytes'])
            except (FileNotFoundError, ProcessLookupError):
                if pid in roots:
                    raise AdapterError('resource root disappeared')
            # PermissionError propagates; never turn unavailable counters into 0.
        return dict(rss_bytes=rss,read_bytes=read,write_bytes=write,process_ids=sorted(selected),
                    boundary='database_and_adapter_process_trees',database_start_tick=self.db_start)

    def stats(self, body, identity):
        result=self.resources()
        with self.search_connection(check_alive=True) as conn:
            result.update(self.tasks(conn))
        result['oldest_task_age_seconds']=max(0,float(result['oldest_task_age_seconds']))
        return result

    def audit(self, body, identity):
        if body.get('scenario')!=self.scenario or body.get('round')!=self.round:
            raise AdapterError('audit round mismatch')
        with self.audit_lock:
            return dict(passed=self.audit_queries>0 and self.audit_violations==0,
                        checked_queries=self.audit_queries,violations=self.audit_violations,
                        scope='candidates_and_results',scenario=self.scenario,round=self.round,
                        evidence_chain=self.audit_chain)

    def close_audit(self):
        with self.audit_lock:
            if self.audit_stream is not None:
                self.audit_stream.close()
                self.audit_stream = None

    def capabilities(self, body, identity):
        self.resources()
        return {name:self.verified and self.usable for name in CAPABILITIES}

    def preflight(self):
        """Real provider, AI columns, indexes, SQL fusion and RR snapshot checks."""
        self.resources()
        try:
            self.mock_health()
        except Exception as exc:
            raise AdapterError('Mock AI health check failed at ' + self.config['mock_url']
                               + '; start the fixture-backed mock before preflight: ' + str(exc)) from exc
        self.schema()
        self.epoch=uuid.uuid4().hex
        self.scenario='preflight';self.round=0
        self.load_base(count=1)
        self.await_all(120,indexes=False)
        self.indexes()
        self.await_all(120)
        with self.connection() as conn:
            row=self.sql(conn,'SELECT * FROM docs ORDER BY tenant_id,doc_id LIMIT 1')[0]
            if row['text_vec'] is None or row['image_vec'] is None:
                raise AdapterError('preflight requires first business row to have both modalities')
            if row['tenant_id'] != self.identities['alice']['tenant_id'] or row['visibility'] != 'public':
                raise AdapterError('first preflight row must be public in alice tenant')
            vec=self.vector(row['text_vec'])
            for col in ('text_vec','image_vec'):
                plan=self.sql(conn,f'EXPLAIN SELECT doc_id FROM docs ORDER BY cosine_distance({col},%s) APPROXIMATE LIMIT 10',(vec,))
                if not self.plan_uses_index(plan,'idx_'+col,'VECTOR INDEX'):
                    raise AdapterError('ANN plan did not reference configured index '+col)
            self.snapshot(conn)
            before=self.sql(conn,'SELECT content_version FROM docs WHERE tenant_id=%s AND doc_id=%s',(row['tenant_id'],row['doc_id']))
            with self.connection() as writer:
                self.sql(writer,'UPDATE docs SET content_version=content_version+1 WHERE tenant_id=%s AND doc_id=%s',(row['tenant_id'],row['doc_id']))
            after=self.sql(conn,'SELECT content_version FROM docs WHERE tenant_id=%s AND doc_id=%s',(row['tenant_id'],row['doc_id']))
            if before!=after:
                raise AdapterError('repeatable-read snapshot not preserved')
            conn.rollback()
        probe=dict(query_id='preflight',top_k=10,model_version=self.version,routes=list(ROUTES),
                   filter={},text_vector=json.loads(vec),image_vector=json.loads(self.vector(row['image_vec'])),
                   text=row['title'],mode='ann',rerank=False)
        result=self.search(probe,'alice')
        if not result['hits']:
            raise AdapterError('SQL fusion probe returned no hits')
        self.verified=True
        self.usable=True
        (self.evidence/'preflight.json').write_text(encoded(dict(capabilities=self.capabilities({},'admin'),probe=result)))

    def dispatch(self, operation, body, identity):
        if operation in ADMIN and identity!='admin':
            raise AdapterError('admin operation',403)
        if operation not in ADMIN | {'search','upsert','delete','import_batch','wait_ready'}:
            raise AdapterError('unsupported operation',404)
        if operation=='reset':
            with self.lifecycle:
                if self.active or self.resetting:
                    raise AdapterError('reset requires quiescent adapter')
                self.resetting=True
            try:
                with self.write_lock:
                    return self.reset(body,identity)
            finally:
                with self.lifecycle:
                    self.resetting=False
        with self.lifecycle:
            if self.resetting:
                raise AdapterError('reset in progress')
            if not self.usable and operation not in {'capabilities','stats'}:
                raise AdapterError('dataset is not ready; a successful reset is required')
            self.active+=1
        try:
            if operation in {'upsert','delete','import_batch'}:
                return self.mutate(operation,body,identity)
            return getattr(self,operation)(body,identity)
        finally:
            with self.lifecycle:
                self.active-=1


def handler(adapter):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            status=200
            try:
                authorization=self.headers.get('Authorization','')
                identity=next((name for name,token in adapter.tokens.items()
                               if hmac.compare_digest(authorization,'Bearer '+token)),None)
                if identity is None:
                    raise AdapterError('invalid bearer token',401)
                length=int(self.headers.get('Content-Length','0'))
                if not 0 < length <= 1024*1024:
                    raise AdapterError('invalid request size',413)
                self.connection.settimeout(30)
                body=json.loads(self.rfile.read(length))
                if not isinstance(body,dict):
                    raise AdapterError('JSON object required',400)
                result=adapter.dispatch(self.path.removeprefix('/'),body,identity)
            except AdapterError as exc:
                status=exc.status;result={'error':str(exc)}
            except (ValueError,KeyError,TypeError):
                status=400;result={'error':'invalid request'}
            except Exception as exc:
                # SQL exceptions can contain supplied data. Keep HTTP responses
                # generic; local evidence records the class and numeric SQL code.
                status=500;result={'error':'database/adapter failure','exception':type(exc).__name__}
                if isinstance(exc,pymysql.MySQLError) and exc.args:
                    result['sql_error_code']=exc.args[0]
                with (adapter.evidence/'errors.jsonl').open('a') as stream:
                    stream.write(encoded(dict(time=time.time(),path=self.path,detail=str(exc),**result))+'\n')
            payload=encoded(result).encode()
            self.send_response(status)
            self.send_header('Content-Type','application/json')
            self.send_header('Content-Length',str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
    return Handler


class SearchHTTPServer(ThreadingHTTPServer):
    request_queue_size = socket.SOMAXCONN

    def __init__(self, address, adapter):
        self.adapter = adapter
        self.workers = ThreadPoolExecutor(max_workers=64, thread_name_prefix='search-http')
        self.slots = threading.BoundedSemaphore(64)
        super().__init__(address, handler(adapter))

    def process_request(self, request, address):
        self.slots.acquire()
        try:
            self.workers.submit(self.run_request, request, address)
        except BaseException:
            self.slots.release()
            raise

    def run_request(self, request, address):
        try:
            self.process_request_thread(request, address)
        finally:
            self.slots.release()

    def service_actions(self):
        self.adapter.reap_snapshots()

    def server_close(self):
        super().server_close()
        self.workers.shutdown()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--check',action='store_true',help='run real database preflight and exit without listening')
    parser.add_argument('--diagnose-indexes',action='store_true',help='save existing index plans/results without resetting data or listening')
    parser.add_argument('--diagnose-readiness',action='store_true',help='save Mock health, pending AI errors and missing vectors without resetting data')
    args=parser.parse_args()
    try:
        config = json.loads(args.config.read_text())
        config['dataset'] = str((args.config.parent / config['dataset']).resolve(strict=True))
        adapter=DatabaseAdapter(config, diagnostics_only=args.diagnose_indexes or args.diagnose_readiness)
    except ValueError as exc:
        parser.error(str(exc))
    if args.diagnose_readiness:
        print('Readiness diagnostics saved to ' + str(adapter.diagnose_readiness()), flush=True)
        return
    if args.diagnose_indexes:
        print('Index diagnostics saved to ' + str(adapter.diagnose_indexes()), flush=True)
        return
    try:
        adapter.preflight()
    except Exception as exc:
        try:
            print('Readiness diagnostics saved to ' + str(adapter.diagnose_readiness()), flush=True)
        except Exception as diagnostic_error:
            print('Could not save readiness diagnostics: ' + str(diagnostic_error), flush=True)
        (adapter.evidence/'preflight-failure.json').write_text(encoded(dict(
            capabilities={name:False for name in CAPABILITIES},error=str(exc),exception=type(exc).__name__)))
        raise
    print('Database adapter preflight PASSED',flush=True)
    if args.check:
        adapter.close_snapshots()
        adapter.close_idle_readers()
        adapter.close_audit()
        return
    server=SearchHTTPServer((adapter.config['listen_host'],adapter.config['listen_port']),adapter)
    print('Listening on http://%s:%s' % server.server_address,flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()
        adapter.close_snapshots()
        adapter.close_idle_readers()
        adapter.close_audit()


if __name__=='__main__':
    main()
