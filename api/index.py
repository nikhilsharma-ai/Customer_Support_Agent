import sys
import os
from flask import Flask, jsonify, request, render_template_string

# Allow importing local modules (agent, tools, utils)
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent import run_agent_with_trace

app = Flask(__name__)

# Single-page HTML Chat UI styled exactly like the Streamlit theme
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>ShopBot AI – Customer Support</title>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
    <style>
        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
            font-family: 'Inter', sans-serif;
        }
        body {
            background: linear-gradient(135deg, #0f0c29 0%, #1a1a2e 50%, #16213e 100%);
            min-height: 100vh;
            color: #e8e8f0;
            display: flex;
        }
        /* Sidebar styling */
        .sidebar {
            width: 320px;
            background: rgba(255, 255, 255, 0.04);
            border-right: 1px solid rgba(255, 255, 255, 0.08);
            backdrop-filter: blur(12px);
            padding: 24px;
            display: flex;
            flex-direction: column;
            gap: 20px;
        }
        .sidebar h2 {
            font-size: 1.5rem;
            display: flex;
            align-items: center;
            gap: 8px;
        }
        .sidebar p {
            color: #a0aec0;
            font-size: 0.85rem;
            line-height: 1.4;
        }
        .section-header {
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            color: #6c63ff;
            margin-top: 10px;
        }
        .sample-btn {
            background: rgba(255, 255, 255, 0.05);
            border: 1px solid rgba(255, 255, 255, 0.1);
            color: #e8e8f0;
            padding: 10px 12px;
            border-radius: 8px;
            text-align: left;
            cursor: pointer;
            font-size: 0.85rem;
            transition: all 0.2s ease;
            width: 100%;
        }
        .sample-btn:hover {
            background: rgba(108, 99, 255, 0.15);
            border-color: #6c63ff;
        }
        .clear-btn {
            background: rgba(255, 75, 75, 0.1);
            border: 1px solid rgba(255, 75, 75, 0.2);
            color: #ff4b4b;
            padding: 12px;
            border-radius: 8px;
            cursor: pointer;
            font-weight: 600;
            transition: all 0.2s;
            margin-top: auto;
            width: 100%;
        }
        .clear-btn:hover {
            background: rgba(255, 75, 75, 0.2);
        }
        /* Main chat area */
        .chat-container {
            flex: 1;
            display: flex;
            flex-direction: column;
            height: 100vh;
            max-width: 1000px;
            margin: 0 auto;
            padding: 24px;
        }
        .header {
            padding-bottom: 16px;
            border-bottom: 1px solid rgba(255, 255, 255, 0.08);
            margin-bottom: 20px;
        }
        .header h1 {
            font-size: 2rem;
            margin-bottom: 4px;
        }
        .header p {
            color: #a0aec0;
            font-size: 0.95rem;
        }
        .messages-list {
            flex: 1;
            overflow-y: auto;
            display: flex;
            flex-direction: column;
            gap: 16px;
            padding-right: 8px;
        }
        .welcome-msg {
            text-align: center;
            padding: 60px 0;
            color: #6c757d;
        }
        .welcome-msg .icon {
            font-size: 3.5rem;
            margin-bottom: 12px;
        }
        .welcome-msg p {
            font-size: 1.1rem;
            line-height: 1.6;
        }
        .chat-bubble {
            padding: 14px 18px;
            font-size: 0.95rem;
            line-height: 1.5;
            max-width: 80%;
            box-shadow: 0 4px 20px rgba(0, 0, 0, 0.25);
        }
        .chat-bubble-user {
            background: linear-gradient(135deg, #6c63ff 0%, #a855f7 100%);
            color: #fff;
            border-radius: 18px 18px 4px 18px;
            margin-left: auto;
            box-shadow: 0 4px 20px rgba(108, 99, 255, 0.35);
        }
        .chat-bubble-agent {
            background: rgba(255, 255, 255, 0.07);
            border: 1px solid rgba(255, 255, 255, 0.12);
            color: #e8e8f0;
            border-radius: 18px 18px 18px 4px;
            margin-right: auto;
        }
        /* Input section */
        .input-area {
            display: flex;
            gap: 12px;
            margin-top: 20px;
            padding-top: 16px;
            border-top: 1px solid rgba(255, 255, 255, 0.08);
        }
        .chat-input {
            flex: 1;
            background: rgba(255, 255, 255, 0.06);
            border: 1px solid rgba(255, 255, 255, 0.15);
            border-radius: 12px;
            color: #e8e8f0;
            padding: 14px;
            font-size: 1rem;
            outline: none;
            transition: all 0.2s;
        }
        .chat-input:focus {
            border-color: #6c63ff;
            box-shadow: 0 0 0 3px rgba(108, 99, 255, 0.2);
        }
        .send-btn {
            background: #6c63ff;
            color: #fff;
            border: none;
            border-radius: 12px;
            padding: 0 24px;
            font-size: 1rem;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.2s;
        }
        .send-btn:hover {
            background: #5b52e5;
        }
        .footer {
            text-align: center;
            color: #4a4a6a;
            font-size: 0.75rem;
            margin-top: 20px;
        }
    </style>
</head>
<body>
    <div class="sidebar">
        <h2>🛍️ ShopBot AI</h2>
        <p>An AI customer support agent powered by the ReAct reasoning framework.</p>
        <hr style="border: 0; border-top: 1px solid rgba(255,255,255,0.08);">
        <div class="section-header">💬 Sample Questions</div>
        <button class="sample-btn" onclick="sendQuestion('Where is order ORD-1002?')">Where is order ORD-1002?</button>
        <button class="sample-btn" onclick="sendQuestion('What is the status of order ORD-1005?')">What is the status of order ORD-1005?</button>
        <button class="sample-btn" onclick="sendQuestion('Tell me about product P-101.')">Tell me about product P-101.</button>
        <button class="sample-btn" onclick="sendQuestion('Show me running shoes under ₹6000.')">Show me running shoes under ₹6000.</button>
        <button class="sample-btn" onclick="sendQuestion('Is there a cheaper alternative to the shoes in order ORD-1002?')">Is there a cheaper alternative to the shoes in order ORD-1002?</button>
        <button class="sample-btn" onclick="sendQuestion('Find wireless headphones.')">Find wireless headphones.</button>
        <button class="sample-btn" onclick="sendQuestion('What is in order ORD-1003?')">What is in order ORD-1003?</button>
        <button class="sample-btn" onclick="sendQuestion('I need fitness equipment.')">I need fitness equipment.</button>
        <button class="sample-btn" onclick="sendQuestion('Where is order ORD-9999?')">Where is order ORD-9999?</button>
        <button class="sample-btn" onclick="sendQuestion('Tell me about product P-999.')">Tell me about product P-999.</button>
        <button class="clear-btn" onclick="clearChat()">🗑️ Clear Conversation</button>
    </div>

    <div class="chat-container">
        <div class="header">
            <h1>🛍️ ShopBot AI</h1>
            <p>Your intelligent customer support assistant — powered by ReAct reasoning.</p>
        </div>
        <div class="messages-list" id="messagesList">
            <div class="welcome-msg" id="welcomeMsg">
                <div class="icon">🤖</div>
                <p>Hi! I'm ShopBot AI.<br>
                Ask me about orders, products, or find alternatives.<br>
                <span style="font-size:0.85rem; color:#495057;">Try a sample question from the sidebar →</span></p>
            </div>
        </div>
        <div class="input-area">
            <input type="text" class="chat-input" id="chatInput" placeholder="Ask a question…" onkeydown="if(event.key==='Enter') sendMessage()">
            <button class="send-btn" onclick="sendMessage()">Send 🚀</button>
        </div>
        <div class="footer">
            ShopBot AI &nbsp;|&nbsp; ReAct Agent Demo &nbsp;|&nbsp; Deployed on Vercel
        </div>
    </div>

    <script>
        const messagesList = document.getElementById('messagesList');
        const chatInput = document.getElementById('chatInput');
        const welcomeMsg = document.getElementById('welcomeMsg');
        let conversation = [];

        function appendMessage(role, content) {
            welcomeMsg.style.display = 'none';
            const bubble = document.createElement('div');
            bubble.className = `chat-bubble chat-bubble-${role}`;
            bubble.innerHTML = (role === 'user' ? '👤 ' : '🤖 ') + content.replace(/\\n/g, '<br>');
            messagesList.appendChild(bubble);
            messagesList.scrollTop = messagesList.scrollHeight;
        }

        async function sendQuestion(q) {
            appendMessage('user', q);
            // Show loading placeholder
            const loadingBubble = document.createElement('div');
            loadingBubble.className = 'chat-bubble chat-bubble-agent';
            loadingBubble.innerHTML = '🧠 Reasoning...';
            messagesList.appendChild(loadingBubble);
            messagesList.scrollTop = messagesList.scrollHeight;

            try {
                const response = await fetch('/api/ask', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ question: q })
                });
                const data = await response.json();
                messagesList.removeChild(loadingBubble);
                appendMessage('agent', data.answer);
            } catch (err) {
                messagesList.removeChild(loadingBubble);
                appendMessage('agent', 'Error communicating with the agent.');
            }
        }

        function sendMessage() {
            const val = chatInput.value.strip ? chatInput.value.strip() : chatInput.value.trim();
            if (!val) return;
            chatInput.value = '';
            sendQuestion(val);
        }

        function clearChat() {
            messagesList.innerHTML = '';
            welcomeMsg.style.display = 'block';
            messagesList.appendChild(welcomeMsg);
        }
    </script>
</body>
</html>
"""

@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE)

@app.route("/api/ask", methods=["POST"])
def ask():
    data = request.json or {}
    question = data.get("question", "")
    if not question:
        return jsonify({"answer": "Please provide a question."})
    
    # Run the agent reasoning flow
    answer, _ = run_agent_with_trace(question)
    return jsonify({"answer": answer})

if __name__ == "__main__":
    app.run(port=3000)
