"""多 Agent 协作的 PDF RAG 问答系统入口。

装配逻辑见 application.py，配置见 config.py。
启动：uvicorn main:app --host 0.0.0.0 --port 8000
"""
from application import create_app

app = create_app()

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
