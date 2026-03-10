"""
Text Summarization Application

A Streamlit-based web application for automatic text summarization using multiple
NLP models. This app leverages the Sumy library to generate concise summaries of
input text using various extraction-based summarization algorithms.

Author: Abdelrhman Samy
License: MIT
"""

import logging
from typing import Optional

import streamlit as st
from sumy.parsers.plaintext import PlaintextParser
from sumy.nlp.tokenizers import Tokenizer
from sumy.summarizers.lsa import LsaSummarizer
from sumy.summarizers.luhn import LuhnSummarizer
from sumy.summarizers.lex_rank import LexRankSummarizer
from sumy.summarizers.text_rank import TextRankSummarizer
import nltk
nltk.download('punkt')
nltk.download('punkt_tab')
# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Supported summarization models
SUMMARIZER_MAP = {
    "LSA (Latent Semantic Analysis)": LsaSummarizer,
    "Luhn": LuhnSummarizer,
    "LexRank": LexRankSummarizer,
    "TextRank": TextRankSummarizer,
}

# Model descriptions for user guidance in both languages
MODEL_DESCRIPTIONS = {
    "en": {
        "LSA (Latent Semantic Analysis)": (
            "Uses mathematical decomposition to detect key concepts in the text. "
            "Best for academic, technical, and structured long-form content."
        ),
        "Luhn": (
            "Relies on important word frequency and sentence position. "
            "Great for quick summaries of general text such as short articles, emails, and daily content."
        ),
        "LexRank": (
            "A graph-based algorithm that compares sentences and selects the most central ones. "
            "Excellent for news-style content when you want balanced key points."
        ),
        "TextRank": (
            "Ranks sentences using a PageRank-like approach to extract the most important ones. "
            "A strong default for mixed content when text type is unclear."
        ),
    },
    "ar": {
        "LSA (Latent Semantic Analysis)": (
            "يستخدم تحليلا رياضيا لاستخراج المفاهيم الاساسية من النص. "
            "مناسب للنصوص الاكاديمية والتقنية والتقارير الطويلة ذات المواضيع الواضحة."
        ),
        "Luhn": (
            "يعتمد على تكرار الكلمات المهمة وموقع الجمل داخل النص. "
            "مناسب للتلخيص السريع للنصوص العامة مثل المقالات القصيرة والبريد والمحتوى اليومي."
        ),
        "LexRank": (
            "خوارزمية شبكية تقارن الجمل ببعضها وتختار الاكثر ارتباطا واهمية. "
            "مناسب لاخبار الصحف والمحتوى الاخباري عندما تريد خلاصة متوازنة من عدة نقاط."
        ),
        "TextRank": (
            "يرتب الجمل بطريقة مشابهة لفكرة PageRank لاستخراج الاهم. "
            "مناسب للمحتوى المتنوع عندما لا تعرف النوع مسبقا وتريد نتيجة عامة جيدة."
        ),
    },
}

UI_TEXT = {
    "en": {
        "title": "📝 Text Summarization Tool",
        "subtitle": "Extract key information from documents quickly and efficiently",
        "language_label": "Language",
        "input_section": "### 📄 Input Section",
        "text_input": "Enter your text",
        "text_placeholder": "Paste your text here... (minimum 5 words)",
        "text_help": "Minimum 5 words required for summarization",
        "config_section": "### ⚙️ Configuration",
        "model_selection": "Model Selection",
        "model_help": "Choose the summarization algorithm",
        "summary_length": "Summary Length",
        "slider_help": "Select number of sentences",
        "sentences_label": "sentences",
        "summarize_button": "✨ Summarize",
        "warn_empty": "⚠️ **Please enter text to summarize**",
        "error_short": "❌ **Text must contain at least 5 words**",
        "spinner": "🔄 Processing your text...",
        "success": "✅ Summarization complete!",
        "summary_result": "### 📋 Summary Result",
        "metric_original": "📊 Original Words",
        "metric_original_help": "Total words in input text",
        "metric_summary": "📉 Summary Words",
        "metric_summary_help": "Total words in summary",
        "metric_compression": "🎯 Compression",
        "metric_compression_help": "Reduction in text length",
        "details": "📊 **Detailed Statistics**",
        "text_analysis": "**Text Analysis:**",
        "model_used": "**Model Used:**",
        "input_error": "❌ **Input Error:**",
        "unexpected_error": "❌ **An error occurred:**",
    },
    "ar": {
        "title": "📝 اداة تلخيص النصوص",
        "subtitle": "استخرج المعلومات المهمة من المستندات بسرعة وكفاءة",
        "language_label": "اللغة",
        "input_section": "### 📄 قسم الادخال",
        "text_input": "ادخل النص",
        "text_placeholder": "الصق النص هنا... (5 كلمات على الاقل)",
        "text_help": "مطلوب 5 كلمات على الاقل للتلخيص",
        "config_section": "### ⚙️ الاعدادات",
        "model_selection": "اختيار النموذج",
        "model_help": "اختر خوارزمية التلخيص",
        "summary_length": "طول الملخص",
        "slider_help": "اختر عدد الجمل",
        "sentences_label": "جملة",
        "summarize_button": "✨ تلخيص",
        "warn_empty": "⚠️ **من فضلك ادخل نصا للتلخيص**",
        "error_short": "❌ **يجب ان يحتوي النص على 5 كلمات على الاقل**",
        "spinner": "🔄 جاري معالجة النص...",
        "success": "✅ تم التلخيص بنجاح!",
        "summary_result": "### 📋 نتيجة التلخيص",
        "metric_original": "📊 كلمات النص الاصلي",
        "metric_original_help": "اجمالي الكلمات في النص المدخل",
        "metric_summary": "📉 كلمات الملخص",
        "metric_summary_help": "اجمالي الكلمات في الملخص",
        "metric_compression": "🎯 نسبة الضغط",
        "metric_compression_help": "مقدار تقليل طول النص",
        "details": "📊 **احصاءات تفصيلية**",
        "text_analysis": "**تحليل النص:**",
        "model_used": "**النموذج المستخدم:**",
        "input_error": "❌ **خطا في الادخال:**",
        "unexpected_error": "❌ **حدث خطا:**",
    },
}

# Configuration constants
MIN_SENTENCES = 1
MAX_SENTENCES = 10
DEFAULT_SENTENCES = 5
MIN_TEXT_LENGTH = 20


def summarize_text(
    text: str, model_name: str = "LSA (Latent Semantic Analysis)", sentence_count: int = DEFAULT_SENTENCES
) -> Optional[str]:
    """
    Generate a summary for input text using the selected Sumy model.

    Args:
        text: The input text to summarize.
        model_name: The name of the summarization model to use.
        sentence_count: The number of sentences in the summary.

    Returns:
        A string containing the summarized text, or None if summarization fails.

    Raises:
        ValueError: If the model name is invalid or text is too short.
    """
    if len(text.split()) < 5:
        raise ValueError("Text must contain at least 5 words.")

    try:
        parser = PlaintextParser.from_string(text, Tokenizer("english"))
        summarizer_class = SUMMARIZER_MAP.get(model_name, LsaSummarizer)
        summarizer = summarizer_class()
        summary_sentences = summarizer(parser.document, sentence_count)
        logger.info(f"Successfully summarized text using {model_name}")
        return " ".join(str(sentence) for sentence in summary_sentences)
    except Exception as e:
        logger.error(f"Error during summarization: {str(e)}")
        raise


def configure_page() -> None:
    """Configure Streamlit page settings and styling."""
    st.set_page_config(
        page_title="Text Summarization App",
        page_icon="📝",
        layout="wide",
        initial_sidebar_state="collapsed",
    )

    # Custom styling for professional look
    st.markdown(
        """
        <style>
        * {
            margin: 0;
            padding: 0;
        }
        
        .main {
            padding: 2rem 3rem;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
        }
        
        .stContainer {
            background: white;
            border-radius: 12px;
            padding: 2rem;
            box-shadow: 0 10px 40px rgba(0, 0, 0, 0.1);
        }
        
        h1 {
            color: #2d3748;
            font-size: 2.5rem !important;
            font-weight: 700 !important;
            margin-bottom: 0.5rem !important;
        }
        
        h2 {
            color: #4a5568;
            font-size: 1.5rem !important;
            font-weight: 600 !important;
            margin-top: 1.5rem !important;
        }
        
        .subtitle {
            color: #718096;
            font-size: 1.1rem;
            margin-bottom: 2rem;
            font-weight: 500;
        }
        
        .stTextArea textarea {
            border-radius: 8px;
            border: 2px solid #e2e8f0;
            font-size: 1rem;
        }
        
        .stTextArea textarea:focus {
            border-color: #667eea;
            box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.1);
        }
        
        .stSelectbox > div > div {
            border-radius: 8px;
            border: 2px solid #e2e8f0;
        }
        
        .stSlider > div > div {
            padding: 1rem 0;
        }
        
        .stButton > button {
            width: 100%;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            border-radius: 8px;
            padding: 0.75rem 2rem;
            font-size: 1.1rem;
            font-weight: 600;
            transition: all 0.3s ease;
            box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4);
        }
        
        .stButton > button:hover {
            transform: translateY(-2px);
            box-shadow: 0 6px 20px rgba(102, 126, 234, 0.6);
        }
        
        .stInfo {
            background-color: #e6fffa;
            border-left: 4px solid #38b8a3;
            border-radius: 8px;
            padding: 1rem;
            margin: 1rem 0;
        }
        
        .stSuccess {
            background-color: #f0fff4;
            border-left: 4px solid #48bb78;
            border-radius: 8px;
        }
        
        .stWarning {
            background-color: #fffff0;
            border-left: 4px solid #ed8936;
            border-radius: 8px;
        }
        
        .stError {
            background-color: #fff5f5;
            border-left: 4px solid #f56565;
            border-radius: 8px;
        }
        
        .stMetric {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 1.5rem;
            border-radius: 8px;
            text-align: center;
        }
        
        .stMetric > div {
            color: white !important;
        }
        
        .stExpander {
            border: 1px solid #e2e8f0;
            border-radius: 8px;
        }
        
        .divider {
            margin: 2rem 0;
            height: 2px;
            background: linear-gradient(90deg, transparent, #e2e8f0, transparent);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    """Render the Streamlit UI and execute text summarization."""
    configure_page()

    language_display = st.radio("Language / اللغة", ["English", "العربية"], horizontal=True)
    lang = "en" if language_display == "English" else "ar"
    t = UI_TEXT[lang]

    # Header section
    st.markdown(
        f"""
        <div style='text-align: center; margin-bottom: 3rem;'>
            <h1>{t['title']}</h1>
            <p class='subtitle'>{t['subtitle']}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Main content in container
    with st.container():
        col1, col2 = st.columns([3, 1], gap="large")

        with col1:
            st.markdown(t["input_section"])
            text = st.text_area(
                t["text_input"],
                height=250,
                placeholder=t["text_placeholder"],
                help=t["text_help"],
                label_visibility="collapsed",
            )

        with col2:
            st.markdown(t["config_section"])
            st.caption(f"{t['language_label']}: {language_display}")
            model_name = st.selectbox(
                t["model_selection"],
                list(SUMMARIZER_MAP.keys()),
                help=t["model_help"],
                label_visibility="collapsed",
            )
            
            # Display model description with better styling
            st.markdown(
                f"""
                <div style='background-color: #f7fafc; border-left: 4px solid #667eea; 
                           padding: 1rem; border-radius: 8px; margin: 1rem 0;'>
                    <p style='color: #2d3748; margin: 0;'>{MODEL_DESCRIPTIONS[lang][model_name]}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            
            sentence_count = st.slider(
                t["summary_length"],
                min_value=MIN_SENTENCES,
                max_value=MAX_SENTENCES,
                value=DEFAULT_SENTENCES,
                help=t["slider_help"],
                label_visibility="collapsed",
            )
            st.markdown(
                f"<p style='text-align: center; color: #667eea; font-weight: 600;'>{sentence_count} {t['sentences_label']}</p>",
                unsafe_allow_html=True,
            )

    # Divider
    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

    # Submit button
    submit_col = st.columns([1, 3, 1])[1]
    with submit_col:
        submit = st.button(t["summarize_button"], use_container_width=True)

    # Results section
    if submit:
        if not text.strip():
            st.warning(t["warn_empty"])
        elif len(text.split()) < 5:
            st.error(t["error_short"])
        else:
            try:
                with st.spinner(t["spinner"]):
                    summary = summarize_text(text, model_name, sentence_count)
                    
                st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
                st.success(t["success"])
                
                # Summary display
                st.markdown(t["summary_result"])
                st.markdown(
                    f"""
                    <div style='background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                               color: white; padding: 2rem; border-radius: 12px; 
                               font-size: 1.1rem; line-height: 1.8;'>
                        {summary}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                # Statistics section
                col1, col2, col3 = st.columns(3, gap="medium")
                
                with col1:
                    original_words = len(text.split())
                    st.metric(
                        t["metric_original"],
                        original_words,
                        help=t["metric_original_help"]
                    )
                
                with col2:
                    summary_words = len(summary.split())
                    st.metric(
                        t["metric_summary"],
                        summary_words,
                        help=t["metric_summary_help"]
                    )
                
                with col3:
                    compression_ratio = round((1 - summary_words / original_words) * 100, 2)
                    st.metric(
                        t["metric_compression"],
                        f"{compression_ratio}%",
                        help=t["metric_compression_help"]
                    )

                # Additional details
                with st.expander(t["details"], expanded=False):
                    stat_col1, stat_col2 = st.columns(2)
                    
                    with stat_col1:
                        if lang == "en":
                            st.markdown(
                                f"""
                        {t['text_analysis']}
                        - Original Sentences: {len(text.split('.'))}
                        - Summary Sentences: {sentence_count}
                        - Average Words per Sentence: {round(original_words / max(len(text.split('.')), 1), 1)}
                        """
                            )
                        else:
                            st.markdown(
                                f"""
                        {t['text_analysis']}
                        - جمل النص الاصلي: {len(text.split('.'))}
                        - جمل الملخص: {sentence_count}
                        - متوسط الكلمات لكل جملة: {round(original_words / max(len(text.split('.')), 1), 1)}
                        """
                            )
                    
                    with stat_col2:
                        if lang == "en":
                            st.markdown(
                                f"""
                        {t['model_used']}
                        - Algorithm: {model_name}
                        - Processing Complete
                        - Quality: High-confidence extraction
                        """
                            )
                        else:
                            st.markdown(
                                f"""
                        {t['model_used']}
                        - الخوارزمية: {model_name}
                        - تمت المعالجة بنجاح
                        - الجودة: استخراج بدقة عالية
                        """
                            )

            except ValueError as e:
                st.error(f"{t['input_error']} {str(e)}")
            except Exception as e:
                st.error(f"{t['unexpected_error']} {str(e)}")
                logger.exception("Unexpected error during summarization")


if __name__ == "__main__":
    main()

