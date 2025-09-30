import validators
import streamlit as st
from langchain.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain.chains.summarize import load_summarize_chain
from langchain_community.document_loaders import YoutubeLoader, UnstructuredURLLoader

# Streamlit app
st.set_page_config(page_title="LangChain : Summarize from YouTube or URL", layout="wide")
st.title("LangChain : Summarize from YouTube or URL")
st.subheader("Summarize a URL or YouTube Video")

# Sidebar for API key
with st.sidebar:
    groq_api_key = st.text_input("Groq API Key", type="password")

# URL input
generic_url = st.text_input("Enter a URL or YouTube link", value="")

# Prompt template
prompt_template = """Provide a summary of the following content in 300 words:

content: {text}

Summary:"""
prompt = PromptTemplate(input_variables=["text"], template=prompt_template)

# Summarize button
if st.button("Summarize Content"):
    if not groq_api_key.strip() or not generic_url.strip():
        st.error("⚠️ Please enter both the Groq API key and a URL/YouTube link")
    elif not validators.url(generic_url):
        st.error("⚠️ Please enter a valid URL")
    else:
        try:
            with st.spinner("🔎 Loading content..."):
                # Load data (YouTube vs URL)
                if "youtube.com" in generic_url or "youtu.be" in generic_url:
                    try:
                        loader = YoutubeLoader.from_youtube_url(generic_url, add_video_info=True)
                        docs = loader.load()
                    except Exception:
                        st.error("⚠️ No transcript available for this YouTube video. Try another link.")
                        docs = []
                else:
                    loader = UnstructuredURLLoader(
                        urls=[generic_url],   # ✅ correct param name
                        ssl_verify=False,
                        headers={"User-Agent": "Mozilla/5.0"}
                    )
                    docs = loader.load()

            if not docs:
                st.warning("⚠️ No content could be loaded from the provided link.")
            else:
                st.success(f"✅ Loaded {len(docs)} document chunks")

                try:
                    with st.spinner("🧠 Summarizing with Groq LLM..."):
                        # Define LLM
                        llm = ChatGroq(api_key=groq_api_key, model_name="llama-3.1-8b-instant")

                        # Summarization chain
                        chain = load_summarize_chain(llm, chain_type="stuff", prompt=prompt)
                        output = chain.run(docs)

                        st.subheader("📌 Summary:")
                        st.write(output)

                except Exception as e:
                    st.error(f"❌ LLM chain failed: {str(e)}")

        except Exception as e:
            st.error(f"❌ Loader failed: {str(e)}")
