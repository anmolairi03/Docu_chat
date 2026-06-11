from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings # llm, embedding model
from pypdf import PdfReader 
from langchain_text_splitters import RecursiveCharacterTextSplitter # text spillter
from langchain_community.vectorstores import FAISS # vector store
from langchain_core.prompts import PromptTemplate # augmentation
from dotenv import load_dotenv
import streamlit as st

load_dotenv()

st.title('Rag Pipeline')
st.text('')
st.text('Ask any question from the given document')
st.text('')
st.text('')

uploaded_files = st.file_uploader(
    "Upload Files",
    type = ['pdf'],
    accept_multiple_files = True    
)

if uploaded_files:
    for file in uploaded_files:
        st.write(f'{file.name} uploaded successfully')


query = st.text_area(
    'Ask any question'
)

if st.button("Ask"):
    text = ""

    for file in uploaded_files:
        reader = PdfReader(file)

        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"

    splitter = RecursiveCharacterTextSplitter(
        chunk_size = 1000,
        chunk_overlap = 200
    )
    
    chunks = splitter.split_text(text)
    
    vector_store = FAISS.from_texts(
        embedding = GoogleGenerativeAIEmbeddings(model = 'gemini-embedding-001'),
        texts = chunks
    )
    
    retriever = vector_store.as_retriever(
        search_type = 'mmr',
        search_kwargs = {'k' : 2}
    )
    
    docs = retriever.invoke(query)
    context = "\n\n".join(doc.page_content for doc in docs).strip()
    
    llm = ChatGoogleGenerativeAI(model = 'gemini-2.5-flash')
    prompt = PromptTemplate(
        template = 'If this {topic} exist in the given {context}, provide a summarised view of the topic',
        input_variables = ['topic', 'context']
    )

    final_prompt = prompt.format(
    context=context,
    topic=query
    )
    
    response = llm.invoke(final_prompt)
    
    st.write(response.content)
    
    
    