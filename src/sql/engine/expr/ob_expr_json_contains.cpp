/*
 * Copyright (c) 2025 OceanBase.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#define USING_LOG_PREFIX SQL_ENG
#include "ob_expr_json_contains.h"
#include <cstring>
#include <optional>
#include "sql/engine/expr/ob_expr_json_func_helper.h"
#include "ob_expr_json_native_path.h"

using namespace oceanbase::common;
using namespace oceanbase::sql;

namespace oceanbase
{
namespace sql
{

namespace
{
using JsonQuery = common::json::Query;
using QueryOwner = std::optional<rust::Box<JsonQuery>>;

// Two-argument CONTAINS has its own per-execution expression context. The
// three-argument form uses the existing path context at the same expression ID.
struct ContainsCandidateCtx : ObExprOperatorCtx
{
  static constexpr int32_t MAX_BYTES = 256;
  struct TargetEntry
  {
    static constexpr int32_t MAX_BYTES = 128;
    char bytes_[MAX_BYTES];
    int32_t length_ = -1;
    QueryOwner parsed_;
  };
  TargetEntry targets_[4];
  unsigned next_target_ = 0;
  char bytes_[MAX_BYTES];
  int32_t length_ = -1;
  uint32_t depth_limit_ = 0;
  QueryOwner parsed_;
};

int get_contains_target(const ObExpr &expr, ObEvalCtx &ctx, MultimodeAlloctor &allocator,
                        QueryOwner &local, const JsonQuery *&target, bool &is_null)
{
  int ret = OB_SUCCESS;
  const ObExpr &arg = *expr.args_[0];
  ObDatum *datum = nullptr;
  ContainsCandidateCtx *cache = nullptr;
  ObString bytes;
  if (expr.arg_cnt_ == 2 && expr.expr_ctx_id_ != ObExpr::INVALID_EXP_CTX_ID
      && arg.datum_meta_.type_ == ObJsonType) {
    if (OB_FAIL(arg.eval(ctx, datum))) {
    } else if (datum->is_null()) {
      is_null = true;
    } else if (datum->len_ > 0 && datum->len_ <= ContainsCandidateCtx::TargetEntry::MAX_BYTES
               && (!arg.obj_meta_.has_lob_header()
                   || (datum->len_ >= sizeof(ObLobCommon) && !datum->get_lob_data().is_mem_loc_
                       && datum->get_lob_data().in_row_))) {
      // Only complete inline documents have self-contained keys. An external
      // or delta LOB can keep its locator while the visible contents change.
      bytes = datum->get_string();
      cache = static_cast<ContainsCandidateCtx *>(ctx.exec_ctx_.get_expr_op_ctx(expr.expr_ctx_id_));
      if (cache == nullptr) {
        ret = ctx.exec_ctx_.create_expr_op_ctx(expr.expr_ctx_id_, cache);
      }
    }
  }
  if (OB_SUCC(ret) && cache != nullptr) {
    for (auto &entry : cache->targets_) {
      if (entry.length_ == bytes.length()
          && std::memcmp(entry.bytes_, bytes.ptr(), bytes.length()) == 0) {
        target = &**entry.parsed_;
        break;
      }
    }
  }
  if (OB_SUCC(ret) && !is_null && target == nullptr) {
    if (OB_FAIL(get_native_json_query(expr, ctx, allocator, 0, local, is_null))) {
    } else if (!is_null && cache != nullptr) {
      auto &entry = cache->targets_[cache->next_target_++ % 4];
      std::memcpy(entry.bytes_, bytes.ptr(), bytes.length());
      entry.length_ = bytes.length();
      entry.parsed_ = std::move(local);
      target = &**entry.parsed_;
    } else if (!is_null) {
      target = &**local;
    }
  }
  return ret;
}

int get_contains_candidate(const ObExpr &expr, ObEvalCtx &ctx, MultimodeAlloctor &allocator,
                           QueryOwner &local, const JsonQuery *&candidate, bool &is_null)
{
  int ret = OB_SUCCESS;
  const ObExpr &arg = *expr.args_[1];
  ContainsCandidateCtx *cache = nullptr;
  ObString text;
  uint32_t depth_limit = 0;
  if (expr.arg_cnt_ == 2 && expr.expr_ctx_id_ != ObExpr::INVALID_EXP_CTX_ID
      && arg.is_const_expr() && arg.datum_meta_.type_ == ObVarcharType
      && !arg.obj_meta_.has_lob_header()) {
    ObDatum *datum = nullptr;
    if (OB_FAIL(arg.eval(ctx, datum))) {
    } else if (datum->is_null()) {
      is_null = true;
    } else if (datum->get_string().length() <= ContainsCandidateCtx::MAX_BYTES) {
      text = datum->get_string();
      depth_limit = ObJsonExprHelper::get_json_text_depth_limit(ObJsonExprHelper::get_json_max_depth_config());
      cache = static_cast<ContainsCandidateCtx *>(ctx.exec_ctx_.get_expr_op_ctx(expr.expr_ctx_id_));
      if (cache == nullptr) {
        ret = ctx.exec_ctx_.create_expr_op_ctx(expr.expr_ctx_id_, cache);
      }
    }
  }
  if (OB_SUCC(ret) && !is_null) {
    if (cache != nullptr && cache->parsed_ && cache->length_ == text.length()
        && cache->depth_limit_ == depth_limit
        && std::memcmp(cache->bytes_, text.ptr(), text.length()) == 0) {
      candidate = &**cache->parsed_;
    } else if (OB_FAIL(get_native_json_query(expr, ctx, allocator, 1, local, is_null))) {
    } else if (!is_null && cache != nullptr) {
      std::memcpy(cache->bytes_, text.ptr(), text.length());
      cache->length_ = text.length();
      cache->depth_limit_ = depth_limit;
      cache->parsed_ = std::move(local);
      candidate = &**cache->parsed_;
    } else if (!is_null) {
      candidate = &**local;
    }
  }
  return ret;
}
} // namespace

ObExprJsonContains::ObExprJsonContains(ObIAllocator &alloc)
    : ObFuncExprOperator(alloc, T_FUN_SYS_JSON_CONTAINS, N_JSON_CONTAINS, MORE_THAN_ONE, VALID_FOR_GENERATED_COL, NOT_ROW_DIMENSION)
{
}

ObExprJsonContains::~ObExprJsonContains()
{
}

int ObExprJsonContains::calc_result_typeN(ObExprResType &type,
                                          ObExprResType *types_stack,
                                          int64_t param_num,
                                          ObExprTypeCtx &type_ctx) const
{
  UNUSED(type_ctx);
  int ret = OB_SUCCESS;
  if (OB_UNLIKELY(param_num > 3)) {
    ret = OB_ERR_PARAM_SIZE;
    ObString func_name_(N_JSON_CONTAINS);
    LOG_USER_ERROR(OB_ERR_PARAM_SIZE, func_name_.length(), func_name_.ptr());
  } else {
    type.set_int32();
    type.set_precision(DEFAULT_PRECISION_FOR_BOOL);
    type.set_scale(ObAccuracy::DDL_DEFAULT_ACCURACY[ObIntType].scale_);
    for (int64_t i = 0; OB_SUCC(ret) && i < 2; i++) {
      ObObjType in_type = types_stack[i].get_type();
      if (!ob_is_string_type(in_type)) {
      } else if (OB_FAIL(ObJsonExprHelper::is_valid_for_json(types_stack, i, N_JSON_CONTAINS))) {
      }
    }
    if (OB_SUCC(ret) && param_num == 3) {
      if (OB_FAIL(ObJsonExprHelper::is_valid_for_path(types_stack, 2))) {
      }
    }
  }
  return ret;
}

int ObExprJsonContains::eval_json_contains(const ObExpr &expr, ObEvalCtx &ctx, ObDatum &res)
{
  INIT_SUCC(ret);
  bool is_null_result = false;
  ObEvalCtx::TempAllocGuard tmp_alloc_g(ctx);
  MultimodeAlloctor temp_allocator(tmp_alloc_g.get_allocator());
  QueryOwner local_target;
  const JsonQuery *json_target = nullptr;
  QueryOwner local_candidate;
  const JsonQuery *json_candidate = nullptr;
  if (OB_FAIL(get_contains_target(
          expr, ctx, temp_allocator, local_target, json_target, is_null_result))) {
  } else if (!ObJsonExprHelper::is_convertible_to_json(expr.args_[1]->datum_meta_.type_)) {
    ret = OB_ERR_INVALID_TYPE_FOR_JSON;
    LOG_USER_ERROR(OB_ERR_INVALID_TYPE_FOR_JSON, 2, N_JSON_CONTAINS);
  } else if (!is_null_result && OB_FAIL(get_contains_candidate(
                 expr, ctx, temp_allocator, local_candidate, json_candidate, is_null_result))) {
  }

  common::json::BoolResult comparison = common::json::BoolResult();
  if (!is_null_result && OB_SUCC(ret) && expr.arg_cnt_ == 3) {
    JsonPathCache ctx_cache;
    JsonPathCache *path_cache = get_native_path_cache_ctx(expr.expr_ctx_id_, &ctx.exec_ctx_);
    path_cache = ((path_cache != NULL) ? path_cache : &ctx_cache);
    ObDatum *path_data = NULL;
    if (OB_FAIL(temp_allocator.eval_arg(expr.args_[2], ctx, path_data))) {
    } else if (expr.args_[2]->datum_meta_.type_ == ObNullType || path_data->is_null()) {
      is_null_result = true;
    } else {
      ObString path_val = path_data->get_string();
      const common::json::Path *json_path = NULL;
      if (OB_FAIL(ObJsonExprHelper::get_json_or_str_data(
              expr.args_[2], ctx, temp_allocator, path_val, is_null_result))) {
      } else if (OB_FAIL(find_and_add_native_path_cache(
                     path_cache, json_path, path_val, 2, false))) {
      } else {
        comparison = json_target->contains_at_path(*json_candidate, *json_path);
      }
    }
  } else if (!is_null_result && OB_SUCC(ret)) {
    comparison = json_target->contains(*json_candidate);
  }

  if (OB_FAIL(ret)) {
  } else if (comparison.platform_error != OB_SUCCESS) {
    ret = comparison.platform_error;
  } else if (comparison.status != common::json::Status::Ok) {
    ret = comparison.status == common::json::Status::NumericOverflow
              ? OB_NUMERIC_OVERFLOW
              : comparison.status == common::json::Status::UnsupportedComparison
                    ? OB_OP_NOT_ALLOW : OB_ERR_INVALID_JSON_TEXT_IN_PARAM;
  } else if (comparison.is_null || is_null_result) {
    res.set_null();
  } else {
    res.set_int(static_cast<int64_t>(comparison.value));
  }
  return ret;
}

int ObExprJsonContains::cg_expr(ObExprCGCtx &expr_cg_ctx,
                                const ObRawExpr &raw_expr,
                                ObExpr &rt_expr) const
{
  UNUSED(expr_cg_ctx);
  UNUSED(raw_expr);
  rt_expr.eval_func_ = eval_json_contains;
  return OB_SUCCESS;
}

}
}
