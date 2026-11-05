-- Ch08 协作护栏 DDL:工具审计日志表(照 models.ToolAuditLog 逐列对齐)

CREATE TABLE IF NOT EXISTS tool_audit_logs (
  id BIGINT AUTO_INCREMENT PRIMARY KEY,
  conversation_id BIGINT NULL COMMENT '会话id,匿名 NULL',
  turn INT NULL COMMENT '第几轮',
  tool_name VARCHAR(64) NOT NULL COMMENT '工具名',
  status VARCHAR(24) NOT NULL COMMENT 'ok/blocked/error/schema_blocked/timeout',
  reason VARCHAR(300) NULL COMMENT '拦截/失败原因',
  payload TEXT NULL COMMENT '关键出入参 JSON',
  duration_ms INT NULL COMMENT '执行耗时(毫秒)',
  created_at DATETIME DEFAULT CURRENT_TIMESTAMP
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='工具审计日志(引擎每次拦截/执行一条)';
