-- Ch09 CSAT 满意度调查 DDL(照 app/db/models.py 逐列对齐)
-- 1) tickets.status 枚举扩 csat_pending;2) 新建 csat_surveys 独立调查表

SET NAMES utf8mb4;

ALTER TABLE tickets
  MODIFY COLUMN status ENUM('open','processing','resolved','csat_pending') NOT NULL DEFAULT 'open'
  COMMENT '工单状态;csat_pending=用户点未解决待评价(临时态)';

CREATE TABLE IF NOT EXISTS csat_surveys (
  id              BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
  conversation_id BIGINT UNSIGNED NOT NULL COMMENT '关联会话',
  ticket_id       BIGINT UNSIGNED NULL COMMENT '关联工单,可空;ON DELETE SET NULL',
  score           TINYINT UNSIGNED NOT NULL COMMENT '1-5 星(API 层 pydantic 校验)',
  comment         TEXT NULL COMMENT '文字反馈,可空',
  created_at      DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY (id),
  KEY idx_conv (conversation_id),
  KEY idx_ticket (ticket_id),
  CONSTRAINT fk_csat_ticket FOREIGN KEY (ticket_id) REFERENCES tickets (ticket_no) ON DELETE SET NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='满意度调查独立表(Ch09)';
