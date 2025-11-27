این پروژه یک سیستم RAG ساده و کاربردی است که با استفاده از Cloudflare AI، ChromaDB و FastAPI پیاده‌سازی شده است. اسناد موجود در پوشه docs ابتدا به چندین chunk تقسیم می‌شوند، سپس برای هر chunk یک امبدینگ توسط مدل BGE در Cloudflare تولید و در ChromaDB ذخیره می‌شود.

در زمان پرسش، ابتدا پرسش کاربر امبدینگ‌گیری می‌شود و سپس نزدیک‌ترین اسناد مرتبط از ChromaDB بازیابی می‌گردند. این context به مدل Llama-3.1 Cloudflare ارسال می‌شود تا پاسخی مبتنی بر داده‌های داخلی تولید کند. مسیر ‎/ask‎ در FastAPI یک API برای ارسال پرسش و دریافت پاسخ RAG فراهم می‌کند.

<img width="898" height="840" alt="Screenshot (112)" src="https://github.com/user-attachments/assets/f2c3b43d-a20e-4fe3-9fa3-92c929670479" />


<img width="940" height="790" alt="Screenshot (111)" src="https://github.com/user-attachments/assets/4aad9d14-1fe6-4243-9426-6ae1b6878822" />
