import streamlit as st
from langchain_groq import ChatGroq
from langchain_community.utilities import ArxivAPIWrapper, WikipediaAPIWrapper
from langchain_community.tools import ArxivQueryRun, WikipediaQueryRun, DuckDuckGoSearchRun
from langchain_community.document_loaders import WebBaseLoader
from langchain.agents import initialize_agent, AgentType, Tool
from langchain_community.callbacks.streamlit import StreamlitCallbackHandler
from langchain.memory import ConversationBufferMemory
from langchain.text_splitter import RecursiveCharacterTextSplitter
from datetime import datetime
import time
import requests
from urllib3.exceptions import MaxRetryError, NameResolutionError
from socket import gaierror

# --- SETUP --- #
st.set_page_config(
    page_title="🌐 OmniSearch AI",
    page_icon="🔍",
    layout="wide"
)

# Custom CSS for professional UI
def inject_custom_css():
    st.markdown("""
    <style>
        .main {
            background-color: #f8f9fa;
            padding: 2rem;
        }
        .stTextInput input {
            border-radius: 20px;
            padding: 12px 18px;
            font-size: 16px;
        }
        .stChatMessage {
            border-radius: 15px;
            padding: 18px;
            margin: 12px 0;
            box-shadow: 0 4px 12px rgba(0,0,0,0.1);
        }
        .assistant-message {
            background: linear-gradient(135deg, #f5f7fa 0%, #e4e8f0 100%);
            border-left: 4px solid #6e48aa;
        }
        .user-message {
            background: linear-gradient(135deg, #e6f7ff 0%, #d0ebff 100%);
            border-left: 4px solid #1890ff;
        }
        .sidebar .sidebar-content {
            background: linear-gradient(180deg, #2c3e50 0%, #4ca1af 100%);
            color: white;
            padding: 2rem 1rem;
        }
        .stMarkdown h1 {
            color: #2c3e50;
            text-align: center;
            margin-bottom: 1.5rem;
            font-weight: 700;
        }
        .source-tag {
            background-color: #6e48aa;
            color: white;
            padding: 2px 8px;
            border-radius: 12px;
            font-size: 0.8em;
            margin-right: 6px;
            display: inline-block;
        }
        .error-message {
            color: #d32f2f;
            font-weight: bold;
        }
    </style>
    """, unsafe_allow_html=True)

inject_custom_css()

# --- SESSION STATE --- #
if "messages" not in st.session_state:
    st.session_state.messages = [{
        "role": "assistant",
        "content": "🌐 Welcome to OmniSearch AI! I can retrieve information from academic papers, Wikipedia, and the web. How can I assist you today?",
        "timestamp": datetime.now().isoformat(),
        "sources": []
    }]

# System instructions for consistent responses
SYSTEM_INSTRUCTIONS = """
You are OmniSearch AI, a reliable knowledge assistant. Follow these guidelines:
1. Provide factual, well-researched information
2. Cite sources when available
3. Be concise but thorough
4. For personal questions, respond professionally
5. If unsure, say you don't know rather than guessing

When asked about yourself: "I am OmniSearch AI, an advanced knowledge assistant designed to help you find reliable information."
"""

# --- SEARCH TOOLS --- #
def setup_search_tools():
    # Academic search with retry mechanism
    arxiv_tool = ArxivQueryRun(
        api_wrapper=ArxivAPIWrapper(
            top_k_results=3,
            doc_content_chars_max=3000,
            load_max_docs=3
        ),
        name="arxiv_search",
        description="For academic research papers from arXiv."
    )
    
    # Wikipedia search
    wiki_tool = WikipediaQueryRun(
        api_wrapper=WikipediaAPIWrapper(
            top_k_results=3,
            doc_content_chars_max=3000
        ),
        name="wikipedia_search",
        description="For factual information from Wikipedia."
    )
    
    # Web search with DuckDuckGo
    web_search = DuckDuckGoSearchRun(
        name="web_search",
        description="For current information from the web."
    )
    
    # Robust web content extractor with comprehensive error handling
    def web_content_extractor(url: str) -> str:
        """Extracts and processes content from web pages with advanced error handling"""
        max_retries = 2
        timeout = 10  # seconds
        
        # Validate URL format
        if not url.startswith(('http://', 'https://')):
            url = 'https://' + url
            
        for attempt in range(max_retries):
            try:
                # First verify the domain resolves
                try:
                    domain = url.split('//')[1].split('/')[0]
                    requests.get(f"https://{domain}", timeout=5)
                except (requests.exceptions.RequestException, gaierror):
                    return f"Error: Could not resolve domain {domain}"

                # Then load the content
                loader = WebBaseLoader(
                    url,
                    requests_kwargs={'timeout': timeout}
                )
                documents = loader.load()
                text_splitter = RecursiveCharacterTextSplitter(
                    chunk_size=2500,
                    chunk_overlap=400,
                    length_function=len
                )
                docs = text_splitter.split_documents(documents)
                return "\n\n".join([doc.page_content[:6000] for doc in docs][:3])
                
            except NameResolutionError as e:
                return f"Error: Could not resolve domain name ({str(e)})"
            except MaxRetryError as e:
                if attempt == max_retries - 1:
                    return f"Error: Maximum retries exceeded for {url}"
                time.sleep(1)
            except gaierror as e:
                return f"Error: DNS resolution failed for {url.split('//')[1].split('/')[0]}"
            except requests.exceptions.SSLError:
                return f"Error: SSL certificate verification failed for {url}"
            except requests.exceptions.Timeout:
                if attempt == max_retries - 1:
                    return f"Error: Request timed out after {timeout} seconds"
                time.sleep(1)
            except requests.exceptions.TooManyRedirects:
                return f"Error: Too many redirects for {url}"
            except requests.exceptions.RequestException as e:
                if attempt == max_retries - 1:
                    return f"Error: Could not extract content from {url} ({str(e)})"
                time.sleep(1)
            except Exception as e:
                if attempt == max_retries - 1:
                    return f"Error: Unexpected error extracting content ({str(e)})"
                time.sleep(1)
        
        return "Error: Content extraction failed after multiple attempts"
    
    web_extractor_tool = Tool(
        name="web_content_extractor",
        func=web_content_extractor,
        description="Extracts content from specific web pages when given a URL."
    )
    
    return [arxiv_tool, wiki_tool, web_search, web_extractor_tool]

# --- AGENT INITIALIZATION --- #
def get_agent(api_key):
    llm = ChatGroq(
        groq_api_key=api_key,
        model_name="llama3-70b-8192",
        temperature=0.3,
        max_tokens=4000
    )
    
    tools = setup_search_tools()
    
    memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True,
        input_key="input"
    )
    
    agent = initialize_agent(
        tools,
        llm,
        agent=AgentType.STRUCTURED_CHAT_ZERO_SHOT_REACT_DESCRIPTION,
        memory=memory,
        verbose=False,
        handle_parsing_errors=True,
        max_iterations=5,
        early_stopping_method="generate"
    )
    
    return agent

# --- STREAMLIT UI --- #
st.title("🌐 OmniSearch AI")
st.caption("Your reliable knowledge assistant powered by Groq & Llama 3")

# Sidebar configuration
with st.sidebar:
    st.header("⚙️ Configuration")
    api_key = st.text_input(
        "🔑 Enter Groq API Key:",
        type="password",
        help="Required for accessing the AI. Get one from https://console.groq.com/keys"
    )
    
    st.divider()
    st.header("🔍 Search Options")
    search_mode = st.selectbox(
        "Search Mode",
        ["Balanced", "Comprehensive", "Quick"],
        index=0
    )
    
    st.divider()
    st.header("📚 Knowledge Sources")
    st.markdown("""
    - **Academic Papers** (arXiv)
    - **Encyclopedia** (Wikipedia)
    - **Web Search** (DuckDuckGo)
    """)

# Display chat messages
for msg in st.session_state.messages:
    avatar = "🤖" if msg["role"] == "assistant" else "👤"
    with st.chat_message(msg["role"], avatar=avatar):
        if msg["content"].startswith("Error:"):
            st.markdown(f'<span class="error-message">{msg["content"]}</span>', unsafe_allow_html=True)
        else:
            st.markdown(msg["content"])
        
        if "sources" in msg and msg["sources"]:
            st.markdown("---")
            with st.expander("📚 Sources"):
                for source in msg["sources"]:
                    st.markdown(f"""
                    <div style="margin-bottom: 10px;">
                        <span class="source-tag">{source['type']}</span>
                        <a href="{source['url']}" target="_blank">{source['title']}</a>
                    </div>
                    """, unsafe_allow_html=True)
        
        if "timestamp" in msg:
            st.caption(datetime.fromisoformat(msg["timestamp"]).strftime("%Y-%m-%d %H:%M"))

# Chat input and processing
if prompt := st.chat_input(placeholder="Ask anything..."):
    if not api_key:
        st.error("❌ Please enter your Groq API key in the sidebar")
        st.stop()
    
    # Add user message
    st.session_state.messages.append({
        "role": "user",
        "content": prompt,
        "timestamp": datetime.now().isoformat()
    })
    
    with st.chat_message("user", avatar="👤"):
        st.markdown(prompt)
    
    # Get AI response with comprehensive error handling
    with st.chat_message("assistant", avatar="🤖"):
        max_retries = 3
        retry_delay = 1  # seconds
        
        for attempt in range(max_retries):
            try:
                agent = get_agent(api_key)
                st_callback = StreamlitCallbackHandler(st.container())
                
                with st.spinner("🔍 Researching your question..."):
                    # Prepend system instructions to the prompt
                    enhanced_prompt = f"{SYSTEM_INSTRUCTIONS}\n\nUser question: {prompt}"
                    response = agent.run({
                        "input": enhanced_prompt,
                        "chat_history": "\n".join([f"{m['role']}: {m['content']}" for m in st.session_state.messages])
                    }, callbacks=[st_callback])
                
                # Process special questions
                if any(q in prompt.lower() for q in ["who created you", "who made you", "who developed you"]):
                    response = "I am OmniSearch AI, an advanced knowledge assistant designed to help you find reliable information."
                
                # Identify sources
                sources = []
                if "arxiv" in response.lower():
                    sources.append({
                        "type": "Academic",
                        "title": "arXiv research papers",
                        "url": "https://arxiv.org"
                    })
                if "wikipedia" in response.lower():
                    sources.append({
                        "type": "Wikipedia",
                        "title": "Wikipedia articles",
                        "url": "https://wikipedia.org"
                    })
                if "http" in response.lower():
                    sources.append({
                        "type": "Web",
                        "title": "Web search results",
                        "url": "https://duckduckgo.com"
                    })
                
                st.markdown(response)
                
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": response,
                    "timestamp": datetime.now().isoformat(),
                    "sources": sources
                })
                break  # Success - exit retry loop
            
            except requests.exceptions.ConnectionError as e:
                if attempt == max_retries - 1:
                    st.error("⚠️ Network error: Could not establish connection. Please check your internet.")
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": "Error: Network connection failed. Please try again later.",
                        "timestamp": datetime.now().isoformat()
                    })
                time.sleep(retry_delay)
            
            except NameResolutionError as e:
                st.error(f"⚠️ DNS Error: Could not resolve domain name ({str(e)})")
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": f"Error: Could not resolve the website address. The domain may not exist or there might be DNS issues.",
                    "timestamp": datetime.now().isoformat()
                })
                break
            
            except Exception as e:
                if attempt == max_retries - 1:
                    st.error(f"⚠️ Unexpected error: {str(e)}")
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": "Error: An unexpected problem occurred. Please try rephrasing your question or try again later.",
                        "timestamp": datetime.now().isoformat()
                    })
                time.sleep(retry_delay)