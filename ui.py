import streamlit as st
from all_rag_here import embed_text, collection, ask_llm   # نام فایل اصلی را جایگزین کن

st.set_page_config(page_title="RAG Company Q&A", layout="centered")

st.title("سوال از اسناد شرکت (RAG)")

query = st.text_area("سوال خود را وارد کنید:", height=120)

if st.button("ارسال"):
    if not query.strip():
        st.warning("سوال نباید خالی باشد.")
    else:
        st.write("⏳ در حال جستجو...")

        # امبدینگ سؤال
        q_emb = embed_text(query)

        # جستجو در Chroma
        result = collection.query(query_embeddings=[q_emb], n_results=3)

        context = "\n---\n".join(result["documents"][0])

        prompt = f"""
        سوال: {query}

        این اطلاعات مرتبط در دیتابیس:

        {context}

        فقط بر اساس این متن‌ها پاسخ بده.
        """

        answer = ask_llm(prompt)

        st.subheader("پاسخ:")
        st.write(answer)

        with st.expander("نمایش کانتکست"):
            st.write(result["documents"][0])
