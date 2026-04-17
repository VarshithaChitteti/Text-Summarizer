**📄 Extractive Text Summarizer (NLP Project)**

**📖 Description**
This project is an Extractive Text Summarization Web Application built using Natural Language Processing (NLP) techniques. It identifies and extracts the most important sentences from a given text to generate a concise summary.
The system uses multiple ranking strategies such as Weighted Scoring and TextRank algorithm to produce accurate and meaningful summaries.
A user-friendly web interface is developed using Streamlit for real-time interaction.

**🚀 Features**
📌 Extractive text summarization
⚡ Real-time summarization using Streamlit
🧠 Multiple ranking algorithms:
Weighted method (TF-IDF, position, frequency)
TextRank (graph-based ranking)
🎚️ Adjustable summary ratio
📝 Title-based summarization support
📊 Summary evaluation module
📚 Sample text inputs included
🛠️ Tech Stack

**Programming Language**
Python

**Libraries & Tools**
Streamlit
NumPy
NLTK / Text Processing Libraries
Scikit-learn (for TF-IDF)

**Concepts Used**
Natural Language Processing (NLP)
Extractive Summarization
Graph-based Ranking (TextRank)

**📂 Project Structure**
project/
│
├── app.py                  # Main Streamlit application
├── summarizer.py           # Core summarization logic
├── preprocessor.py         # Text cleaning & preprocessing
├── feature_extractor.py    # Feature extraction (TF-IDF, etc.)
├── sentence_ranker.py      # Ranking algorithms
├── evaluator.py            # Summary evaluation
├── sample_texts.py         # Sample inputs
├── requirements.txt        # Dependencies

**⚙️ Installation & Setup**
1️⃣ Clone the repository
git clone https://github.com/your-username/text-summarizer.git
cd text-summarizer
2️⃣ Install dependencies
pip install -r requirements.txt
3️⃣ Run the application
streamlit run app.py

**💻 Usage**
Open the app in your browser
Enter or select a sample text
Choose:
Ranking algorithm (Weighted / TextRank)
Summary ratio
Click Summarize

View the generated summary instantly
📊 Algorithms Used
🔹 Weighted Method

Combines multiple features:
TF-IDF scores
Word frequency
Sentence position
Title similarity
🔹 TextRank
Graph-based algorithm
Sentences are nodes
Importance calculated using ranking (similar to PageRank)

**📈 Future Enhancements**
Abstractive summarization (using deep learning)
Multi-language support
PDF/DOC file input
API integration
Improved evaluation metrics

**🧪 Testing**
To ensure the project works properly:
pip install -r requirements.txt
streamlit run app.py

**🤝 Contributing**
Contributions are welcome!
Feel free to fork the repository and submit pull requests.

**📜 License**
This project is licensed under the MIT License.

**👩‍💻 Author**
Varshitha Chitteti
GitHub: https://github.com/VarshithaChitteti

**⭐ Acknowledgment**
This project is developed as part of an academic/learning initiative in Natural Language Processing.
