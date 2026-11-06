# Ch09 T1: ReviewQueue/EvalRun 模型 + LowConfidenceQuestion 加两列


def _cols(model):
    return {c.name for c in model.__table__.columns}


def test_review_queue_model():
    from app.db.models import ReviewQueue
    assert ReviewQueue.__tablename__ == "review_queue"
    assert {"id", "normalized_question", "ai_suggested_answer",
            "occurrence_count", "review_status", "approved_answer",
            "created_at", "updated_at"} <= _cols(ReviewQueue)
    # 用户 DDL 定稿:状态三枚举,默认'待审'
    assert set(ReviewQueue.__table__.c.review_status.type.enums) == {"待审", "通过", "驳回"}


def test_eval_run_model():
    from app.db.models import EvalRun
    assert EvalRun.__tablename__ == "eval_runs"
    assert {"id", "triggered_by", "dataset_size", "metrics", "created_at"} <= _cols(EvalRun)
    assert set(EvalRun.__table__.c.triggered_by.type.enums) == {"定时", "手动"}


def test_low_confidence_question_new_columns():
    from app.db.models import LowConfidenceQuestion
    cols = _cols(LowConfidenceQuestion)
    assert "retrieved_chunks" in cols
    assert "matched_review_id" in cols
