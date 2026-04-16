import gradio as gr
import sys
from dotenv import load_dotenv
import os   
from main import rag_pipeline as pipeline


# Specify the path to the .env file
#dotenv_path = os.path.join(os.path.dirname(__file__), '..', '.env')

# Load the .env file
#load_dotenv(dotenv_path)

# Retrieve the API key from environment variables
#api_key = os.getenv("OPENAI_API_KEY")

def chat_with_rag(user_query, chat_history=None):
    if chat_history is None:
        chat_history = []
    response = pipeline.answer(user_query)
    chat_history.append((user_query, response))
    return "", chat_history

# Gradio UI
with gr.Blocks() as demo:
    gr.Markdown("# 🔍 RAG + LLM Chatbot")

    chatbot = gr.Chatbot()
    user_input = gr.Textbox(placeholder="Ask a question...")
    submit_button = gr.Button("Send")
    clear_button = gr.Button("Clear Chat")

    submit_button.click(chat_with_rag, inputs=[user_input, chatbot], outputs=[user_input, chatbot])
    user_input.submit(chat_with_rag, inputs=[user_input, chatbot], outputs=[user_input, chatbot])
    clear_button.click(lambda: ("", []), outputs=[user_input, chatbot])

# Launch app
if __name__ == "__main__":
    demo.launch()


