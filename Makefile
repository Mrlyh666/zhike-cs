# Ch09: Langfuse 观测栈 + 应用 + 评估流水线
.PHONY: langfuse-up langfuse-down dev eval

langfuse-up:
	docker compose -f docker-compose.langfuse.yml up -d

langfuse-down:
	docker compose -f docker-compose.langfuse.yml down

dev:
	uvicorn app.main:app --port 8000 --reload

eval:
	python -m evals.run_ch09_eval --manual
