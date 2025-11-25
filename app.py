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

def search_supabase(query_vector: list, match_threshold: float = 0.4):
    """
    Smart Search: Fetches ALL chunks above a certain relevance threshold, 
    ignoring arbitrary 'count' limits where possible.
    """
    try:
        # Optimization: Fetch fewer chunks by default for speed (50 vs 500)
        # We still filter by threshold, but we cap the max payload size.
        fetch_count = 75 
        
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

        # Dynamic Cutoff & Capping:
        # We limit the context sent to the LLM to the top 25 chunks to keep latency low (sub-2 seconds).
        # The user can increase this limit if they really need "Deep Search".
        return raw_results[:25]

    except Exception as e:
        st.error(f"Error searching database: {e}")
        return []

def fetch_all_transcripts(limit: int = 100):
    """Fetches full transcripts from the gong_calls table."""
    try:
        response = supabase.table('gong_calls').select('call_id, title, transcript, call_date').limit(limit).execute()
        # Format to match the chunk structure expected by generate_gemini_response
        # We use the full transcript as 'content'
        formatted_results = []
        for row in response.data:
            formatted_results.append({
                'call_id': row['call_id'],
                'content': f"Title: {row['title']}\nDate: {row['call_date']}\nTranscript: {row['transcript']}"
            })
        return formatted_results
    except Exception as e:
        st.error(f"Error fetching full transcripts: {e}")
        return []

def generate_gemini_response(query: str, context_chunks: list, batch_mode: bool = False):
    """
    Generates a response from Gemini 1.5 Pro.
    If batch_mode is True, processes chunks in batches to avoid context limits (Map-Reduce).
    """
    
    model = genai.GenerativeModel('models/gemini-3-pro-preview')
    
    if not batch_mode:
        # Original single-shot logic
        context_text = "\n\n".join([f"Source (Call ID: {chunk.get('call_id', 'Unknown')}): {chunk['content']}" for chunk in context_chunks])
        
        system_prompt = (
            "You are an expert sales analyst. Your sole task is to answer the user's question based EXCLUSIVELY on the provided Context below.\n"
            "STRICT RULES:\n"
            "1. Do NOT use your internal training data. If it's not in the text, say 'NOT_FOUND'.\n"
            "2. Only report what actually happened in the calls.\n"
        )
        
        full_prompt = f"""{system_prompt}\n\nContext:\n{context_text}\n\nUser Question:\n{query}"""
        
        try:
            return model.generate_content(full_prompt, stream=True)
        except Exception as e:
            st.error(f"Error generating response: {e}")
            return None

    else:
        # Batch Processing (Map-Reduce)
        batch_size = 20  # Process 20 calls at a time
        summaries = []
        
        progress_text = "Batch processing transcripts..."
        my_bar = st.progress(0, text=progress_text)
        
        total_batches = (len(context_chunks) + batch_size - 1) // batch_size
        
        for i in range(0, len(context_chunks), batch_size):
            batch = context_chunks[i:i + batch_size]
            
            # Map Step: Summarize this batch relevant to the query
            batch_context = "\n\n".join([f"Call {b.get('call_id')}: {b['content']}" for b in batch])
            batch_prompt = f"""
            Analyze these sales calls specifically to answer: '{query}'.
            Extract ANY relevant details. If nothing relevant is found, output 'NO_DATA'.
            
            Calls:
            {batch_context}
            """
            
            try:
                response = model.generate_content(batch_prompt)
                if response.text and "NO_DATA" not in response.text:
                    summaries.append(response.text)
            except Exception as e:
                print(f"Batch error: {e}")
                
            # Update progress
            current_batch = (i // batch_size) + 1
            my_bar.progress(current_batch / total_batches, text=f"Processing batch {current_batch}/{total_batches}...")

        my_bar.empty()
        
        if not summaries:
            return None # Signal that nothing was found

        # Reduce Step: Final Answer
        combined_summaries = "\n---\n".join(summaries)
        final_prompt = f"""
        You are an expert sales analyst. Here are summaries from multiple batches of sales calls regarding the question: '{query}'.
        Synthesize these summaries into a comprehensive answer.
        
        Summaries:
        {combined_summaries}
        """
        
        try:
            return model.generate_content(final_prompt, stream=True)
        except Exception as e:
            st.error(f"Error generating final response: {e}")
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
    
    search_mode = st.radio("Search Strategy", ["Smart Search (RAG)", "All Calls (Full Context)"])
    
    if search_mode == "Smart Search (RAG)":
        st.info("🧠 Smart Mode: I will automatically find all relevant conversations above the relevance threshold.")
        match_threshold = st.slider("Minimum Relevance Score", 0.0, 1.0, 0.35, 0.05, help="Higher = Stricter. Lower = More results.")
    else:
        st.warning("⚠️ 'All Calls' mode sends ALL transcripts to the AI. This may be slower and cost more tokens.")
        max_calls_limit = st.slider("Max Calls to Process", 10, 1000, 50, 50) # Increased limit to 1000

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
        
        # 1. Generate Embedding (Only needed for RAG, but we verify prompt anyway)
        with st.spinner(f"Processing with {search_mode}..."):
            results = []
            
            if search_mode == "Smart Search (RAG)":
                query_vector = get_embedding(prompt)
                
                if debug_mode:
                    with st.expander("🧠 Embedding Debug"):
                        st.write(f"**Vector generated:** {'Yes' if query_vector else 'No'}")
                        if query_vector:
                            st.write(f"**Dimensions:** {len(query_vector)}")

                if query_vector:
                    # Dynamic Search
                    # We use the user-selected threshold as the baseline "quality bar"
                    results = search_supabase(
                        query_vector, 
                        match_threshold=match_threshold
                    )
            else:
                # Full Context Mode
                results = fetch_all_transcripts(limit=max_calls_limit)

            st.session_state.last_sources = results
            
            if debug_mode:
                with st.expander("🔍 Debug Information"):
                    st.write(f"**Query:** {prompt}")
                    st.write(f"**Mode:** {search_mode}")
                    st.write(f"**Results Found:** {len(results)}")
                    st.write("**Raw Results (First 3):**")
                    st.json(results[:3] if results else [])
            
            if results:
                # Metrics
                unique_calls = {r.get('call_id') for r in results}
                st.caption(f"🔍 Analyzed {len(results)} documents from {len(unique_calls)} unique calls.")

                # 3. Generate Answer
                is_batch = (search_mode == "All Calls (Full Context)")
                response_stream = generate_gemini_response(prompt, results, batch_mode=is_batch)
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
                msg = "No relevant information found."
                if search_mode == "Smart Search (RAG)":
                    msg += " Try lowering the threshold or increasing the call limit."
                message_placeholder.markdown(msg)
                st.session_state.messages.append({"role": "assistant", "content": msg})


