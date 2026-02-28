import gradio as gr
from hybrid_agent import query_agent

# Custom CSS for a more premium look
custom_css = """
body { background-color: #f4f4f9; font-family: 'Inter', sans-serif; }
#component-0 { 
    max-width: 900px !important; 
    margin: auto; 
    box-shadow: 0 4px 12px rgba(0,0,0,0.1); 
    border-radius: 12px;
    background: white;
    padding: 20px;
}
.message-wrap { font-size: 1.05rem; }
.chatbot-title { text-align: center; color: #2c3e50; margin-bottom: 5px; }
.chatbot-desc { text-align: center; color: #7f8c8d; margin-bottom: 20px; font-size: 1.1rem; }
"""

def respond(message, history):
    # Call the hybrid RAG pipeline
    answer, thought_process = query_agent(message)
    
    # Only return the clean answer — thought process stays in server logs
    return answer

with gr.Blocks(css=custom_css, theme=gr.themes.Soft()) as demo:
    gr.Markdown("<h1 class='chatbot-title'>🛒 Smart Retail AI Assistant</h1>")
    gr.Markdown("<p class='chatbot-desc'>Powered by DuckDB SQL Data Warehouse & Ollama Text-to-SQL. Ask about sales trends, exact customer purchases, or specific products.</p>")
    
    chat_interface = gr.ChatInterface(
        respond,
        chatbot=gr.Chatbot(height=500),
        textbox=gr.Textbox(placeholder="E.g., What did mystar46@gmail.com buy in August 2022? or Did anyone buy 'Tiger Beer'?", container=False, scale=7),
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
