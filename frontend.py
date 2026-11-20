import os
import requests
import gradio as gr

# API后端地址（Docker Compose网络中使用服务名）
API_BASE_URL = os.getenv("API_BASE_URL", "http://backend:8000")


def upload_file(file):
    """处理文件上传，调用后端/upload接口"""
    if file is None:
        return "请选择一个PDF文件"
    try:
        with open(file, "rb") as f:
            files = {"file": (os.path.basename(file), f)}
            resp = requests.post(f"{API_BASE_URL}/upload", files=files)
        result = resp.json()
        data = result.get("data") or {}
        if resp.status_code >= 400 or result.get("code"):
            return f"上传失败：{result.get('msg', '未知错误')}（code={result.get('code')}）"
        return f"上传成功！共解析 {data.get('chunk_count', '?')} 个文本块"
    except Exception as e:
        return f"上传失败：{str(e)}"


def chat_message(question, history):
    """处理用户提问，调用后端/chat接口"""
    if not question.strip():
        return history, ""
    try:
        resp = requests.post(
            f"{API_BASE_URL}/chat",
            json={"question": question},
            headers={"Content-Type": "application/json"}
        )
        result = resp.json()
        data = result.get("data") or {}
        if resp.status_code >= 400 or result.get("code"):
            answer = f"请求失败：{result.get('msg', '未知错误')}（{data.get('request_id', '-')}）"
        else:
            answer = data.get("answer", "未收到有效回答")
        history = history + [(question, answer)]
        return history, ""
    except Exception as e:
        history = history + [(question, f"请求失败：{str(e)}")]
        return history, ""


# 构建Gradio界面
with gr.Blocks(title="PDF RAG问答系统") as app:
    gr.Markdown("# PDF知识库问答系统")
    gr.Markdown("上传PDF文档构建知识库，然后向AI提问相关问题。")
    with gr.Row():
        with gr.Column(scale=1):
            file_input = gr.File(label="上传PDF文档", file_types=[".pdf"])
            upload_btn = gr.Button("上传并构建知识库")
            upload_output = gr.Textbox(label="上传状态")
        with gr.Column(scale=3):
            # Gradio 5 中 (问题, 回答) 元组格式需显式指定 type="tuples"
            chatbot = gr.Chatbot(label="对话记录", height=400, type="tuples")
            with gr.Row():
                msg_input = gr.Textbox(
                    label="输入你的问题",
                    placeholder="例如：这篇文档讲了什么？",
                    scale=4
                )
                send_btn = gr.Button("发送")
    # 绑定事件
    upload_btn.click(fn=upload_file, inputs=file_input, outputs=upload_output)
    send_btn.click(fn=chat_message, inputs=[msg_input, chatbot], outputs=[chatbot, msg_input])
    msg_input.submit(fn=chat_message, inputs=[msg_input, chatbot], outputs=[chatbot, msg_input])

if __name__ == "__main__":
    app.launch(server_name="0.0.0.0", server_port=7860)
