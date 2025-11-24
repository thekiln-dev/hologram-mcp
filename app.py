import streamlit as st
import google.generativeai as genai
from supabase import create_client, Client
import os

# --- Configuration & Credentials ---
# Access credentials securely from Streamlit secrets
# For local dev, these are in .streamlit/secrets.toml
# For deployment, add them to the platform's secrets manager
try:
    SUPABASE_URL = st.secrets["SUPABASE_URL"]
    SUPABASE_KEY = st.secrets["SUPABASE_KEY"]
    GOOGLE_API_KEY = st.secrets["GOOGLE_API_KEY"]
except FileNotFoundError:
    st.error("Secrets file not found. Please create .streamlit/secrets.toml")
    st.stop()
except KeyError as e:
    st.error(f"Missing secret: {e}")
    st.stop()

# --- Initialization ---
@st.cache_resource
def init_supabase() -> Client:
    return create_client(SUPABASE_URL, SUPABASE_KEY)

supabase = init_supabase()

genai.configure(api_key=GOOGLE_API_KEY)

# --- Logic ---

def get_embedding(text: str) -> list:
    """Generates embedding for the given text using Gemini."""
    try:
        result = genai.embed_content(
            model="models/text-embedding-004",
            content=text,
            task_type="retrieval_query"
        )
        return result['embedding']
    except Exception as e:
        st.error(f"Error generating embedding: {e}")
        return []

def search_supabase(query_vector: list, match_threshold: float = 0.5, match_count: int = 50, num_calls: int = 20):
    """
    Searches Supabase for relevant chunks, filtering for diversity and a specific number of calls.
    """
    try:
        # Fetch a large, fixed number of chunks to ensure we have enough to select from
        fetch_count = 300 
        response = supabase.rpc(
            'match_call_chunks',
            {
                'query_embedding': query_vector,
                'match_threshold': match_threshold,
                'match_count': fetch_count
            }
        ).execute()
        
        raw_results = response.data
        if not raw_results:
            return []
        
        # Group chunks by call_id, preserving the order of most relevant calls
        call_groups = {}
        unique_call_order = []
        for chunk in raw_results:
            cid = chunk.get('call_id')
            if cid not in call_groups:
                call_groups[cid] = []
                unique_call_order.append(cid)
            call_groups[cid].append(chunk)

        # Filter down to the desired number of unique calls
        calls_to_use = unique_call_order[:num_calls]
        filtered_groups = {cid: call_groups[cid] for cid in calls_to_use}
            
        # Round-robin selection to get a diverse set of chunks up to match_count
        diverse_results = []
        while len(diverse_results) < match_count and filtered_groups:
            for cid in list(filtered_groups.keys()):
                if filtered_groups[cid]:
                    diverse_results.append(filtered_groups[cid].pop(0))
                else:
                    del filtered_groups[cid] # Remove empty group
                
                if len(diverse_results) >= match_count:
                    break
                    
        return diverse_results

    except Exception as e:
        st.error(f"Error searching database: {e}")
        return []

def generate_gemini_response(query: str, context_chunks: list):
    """Generates a response from Gemini 1.5 Pro using the provided context."""
    
    # Construct context string with source identifiers
    context_text = "\n\n".join([f"Source (Call ID: {chunk.get('call_id', 'Unknown')}): {chunk['content']}" for chunk in context_chunks])
    
    system_prompt = (
        "You are an expert sales analyst. Your sole task is to answer the user's question based EXCLUSIVELY on the provided Context below.\n"
        "STRICT RULES:\n"
        "1. Do NOT use your internal training data, general knowledge, or assumptions. If it's not in the text, do not say it.\n"
        "2. Do not provide generic sales advice. Only report what actually happened in the calls.\n"
        "3. If the answer is not in the context, explicitly say: 'NOT_FOUND'.\n"
        "4. If the user asks for a list, extract as many distinct items as possible strictly from the text."
    )
    
    full_prompt = f"""{system_prompt}

Context:
{context_text}

User Question:
{query}
"""
    
    try:
        model = genai.GenerativeModel('models/gemini-3-pro-preview')
        response = model.generate_content(full_prompt, stream=True)
        return response
    except Exception as e:
        st.error(f"Error generating response: {e}")
        return None

# --- UI ---

st.set_page_config(page_title="Gong Sales RAG", page_icon="🤖", layout="wide")

st.title("🤖 Gong Sales Call Assistant")

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []

if "last_sources" not in st.session_state:
    st.session_state.last_sources = []

# Sidebar for settings and sources
with st.sidebar:
    st.header("⚙️ Settings")
    num_calls = st.slider("Number of Calls to Search", 1, 100, 20, 5)
    match_threshold = st.slider("Similarity Threshold", 0.0, 1.0, 0.15, 0.05)
    match_count = st.slider("Total Snippets to Analyze", 10, 200, 50, 10)
    debug_mode = st.checkbox("Debug Mode", value=False)

    st.divider()

    with st.expander("💡 Example Questions"):
        st.markdown("""
        - *What are the most common objections regarding pricing?*
        - *How do prospects mention our competitors?*
        - *What features are customers asking for recently?*
        - *Summarize the pain points from the last 5 calls.*
        - *Did anyone mention budget constraints or timeline issues?*
        """)

    st.header("📚 Source Documents")
    if st.session_state.last_sources:
        st.write("Sources for the last answer:")
        unique_calls = set()
        for source in st.session_state.last_sources:
            call_id = source.get('call_id')
            similarity = source.get('similarity', 0)
            if call_id:
                unique_calls.add((call_id, similarity))
        
        for call_id, similarity in unique_calls:
            st.markdown(f"- **Call ID:** `{call_id}` (Sim: {similarity:.2f})")
    else:
        st.info("Ask a question to see sources here.")

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User Input
if prompt := st.chat_input("Ask about your sales calls..."):
    # Add user message to history
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Process
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        
        # 1. Generate Embedding
        with st.spinner("Searching knowledge base..."):
            query_vector = get_embedding(prompt)
            
            if debug_mode:
                with st.expander("🧠 Embedding Debug"):
                    st.write(f"**Vector generated:** {'Yes' if query_vector else 'No'}")
                    if query_vector:
                        st.write(f"**Dimensions:** {len(query_vector)}")
                        st.write(f"**Sample (first 5):** {query_vector[:5]}")

            if query_vector:
                # 2. Search Supabase
                # Iterative search logic
                results = []
                current_threshold = match_threshold
                attempts = 0
                max_attempts = 3
                
                while not results and attempts < max_attempts:
                    results = search_supabase(
                        query_vector, 
                        match_threshold=current_threshold, 
                        match_count=match_count,
                        num_calls=num_calls
                    )
                    if not results:
                        current_threshold -= 0.05 # Lower threshold if no results
                        attempts += 1
                
                st.session_state.last_sources = results
                
                if debug_mode:
                    with st.expander("🔍 Debug Information"):
                        st.write(f"**Query:** {prompt}")
                        st.write(f"**Threshold:** {match_threshold}")
                        st.write(f"**Results Found:** {len(results)}")
                        st.write("**Raw Results:**")
                        st.json(results)
                
                if results:
                    # Metrics
                    unique_calls = {r.get('call_id') for r in results}
                    st.caption(f"🔍 Analyzed {len(results)} excerpts from {len(unique_calls)} unique calls.")

                    # 3. Generate Answer
                    # Collect full response to check for "NOT_FOUND"
                    response_stream = generate_gemini_response(prompt, results)
                    full_response = ""
                    
                    if response_stream:
                        for chunk in response_stream:
                            if chunk.text:
                                full_response += chunk.text
                                message_placeholder.markdown(full_response + "▌")
                        
                        # Post-processing: If AI didn't find answer, try expanding search (simple heuristic)
                        if "NOT_FOUND" in full_response:
                             # Optional: Auto-retry with more chunks could go here
                             full_response = "I cannot find this information in the provided call transcripts."
                             message_placeholder.markdown(full_response)
                        else:
                             message_placeholder.markdown(full_response)

                        # Add assistant response to history
                        st.session_state.messages.append({"role": "assistant", "content": full_response})
                    else:
                        message_placeholder.markdown("I encountered an error generating the response.")
                else:
                    msg = "I couldn't find any relevant information in the sales calls database."
                    message_placeholder.markdown(msg)
                    st.session_state.messages.append({"role": "assistant", "content": msg})
            else:
                msg = "Failed to process your query (embedding error)."
                message_placeholder.markdown(msg)
                st.session_state.messages.append({"role": "assistant", "content": msg})

