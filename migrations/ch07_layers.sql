-- Ch07 会话上下文管理 · 分层结构 DDL
-- 1) messages 表加 summary 列:层3摘要覆盖标记
-- 2) 新建 conversation_summaries 表:分段摘要,一段一行只追加

ALTER TABLE messages
  ADD COLUMN summary TEXT DEFAULT NULL COMMENT '层3摘要覆盖标记:该消息已被摘要覆盖后置为该段摘要文本';

CREATE TABLE IF NOT EXISTS conversation_summaries (
  id BIGINT AUTO_INCREMENT PRIMARY KEY,
  conversation_id BIGINT NOT NULL,
  layer1_from_msg_id BIGINT NOT NULL COMMENT '摘要覆盖边界:此id之前的消息已进摘要',
  summary_upto_msg_id BIGINT NOT NULL COMMENT '摘要覆盖到哪条消息id',
  summary TEXT NOT NULL COMMENT '摘要文本(纯文本梗概)',
  created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
  seq INT NOT NULL COMMENT '第几段摘要,从1开始',
  UNIQUE KEY uk_conv_seq (conversation_id, seq)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='会话分段摘要';
