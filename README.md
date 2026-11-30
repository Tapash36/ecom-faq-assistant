# 🛒 E-commerce FAQ Assistant

An AI-powered E-commerce FAQ Assistant built with **Python, Streamlit, and Google's Gemini API**. The application aims to provide intelligent responses to customer questions using an AI-powered conversational interface.

## ✨ Features

- 🤖 **AI-Powered Responses:** Uses Google's Gemini API to generate intelligent answers.
- 💬 **Interactive Interface:** Built with Streamlit for a simple and user-friendly experience.
- 📚 **FAQ Dataset:** Includes an expanded training dataset for e-commerce-related questions.
- 🔐 **Secure API Configuration:** Uses environment variables to protect API credentials.
- 🧪 **API Testing:** Includes a separate script to test Gemini API connectivity.

## 🛠️ Technologies Used

| Technology        | Purpose                         |
| ----------------- | ------------------------------- |
| Python            | Core programming language       |
| Streamlit         | Web application interface       |
| Google Gemini API | AI-powered response generation  |
| python-dotenv     | Environment variable management |
| JSON              | FAQ dataset storage             |

## 📁 Project Structure

```text
ecom-faq-assistant/
│
├── app.py                  # Main Streamlit application
├── test_gemini.py          # Gemini API testing
├── requirements.txt        # Python dependencies
├── .gitignore              # Git ignored files
│
└── data/
    └── train_expanded.json # E-commerce FAQ dataset
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd ecom-faq-assistant
```

### 2. Create a Virtual Environment

```bash
python -m venv ecomvenv
```

Activate it on Windows PowerShell:

```powershell
.\ecomvenv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Gemini API

Create a `.env` file in the project root directory.

Add your Gemini API key:

```env
GEMINI_API_KEY=your_gemini_api_key_here
```

Get your API key from [Google AI Studio](https://aistudio.google.com/).

**Important:** Never upload your `.env` file or expose your API key on GitHub.

### 5. Test Gemini API

Run:

```bash
python test_gemini.py
```

### 6. Run the Application

Start the Streamlit application:

```bash
streamlit run app.py
```

The application will normally open in your browser at:

```text
http://localhost:8501
```

## 🔐 Environment Variables

| Variable         | Description                                |
| ---------------- | ------------------------------------------ |
| `GEMINI_API_KEY` | API key used to access Google's Gemini API |

## 🚀 Future Improvements

- Improve FAQ matching and response accuracy.
- Add conversation history.
- Integrate product information and product recommendations.
- Develop customer support analytics.
- Improve the user interface.
- Add a product database integration.
- Deploy the application online.

## 👨‍💻 Author

**Sanjog Tamang and Tapash Pradhan**

AI & Big Data Student

GitHub: [SanjogTamang](https://github.com/SanjogTamang) [Tapash Pradhan](https://github.com/Tapash36)

---

⭐ If you find this project interesting, consider giving it a star!

*Built as a learning project exploring AI-powered customer support and e-commerce applications.*
