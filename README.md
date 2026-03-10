# Text Summarization Tool

A professional Streamlit web application for automatic text summarization using multiple NLP algorithms.

## Features

- **Multiple Summarization Models**: Choose from 4 different extraction-based algorithms
  - LSA (Latent Semantic Analysis)
  - Luhn
  - LexRank
  - TextRank
  
- **Customizable Output**: Control the number of sentences in the generated summary
- **Real-time Statistics**: View compression ratio and word count metrics
- **Intuitive UI**: Clean, professional interface with helpful tooltips
- **Bilingual Guidance**: Switch between English and Arabic model explanations from the UI
- **Error Handling**: Robust validation and error messages

## Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Setup

1. Clone or download the project
2. Navigate to the project directory
3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

Run the application:
```bash
streamlit run app.py
```

The app will open in your default browser at `http://localhost:8501`

### Steps
1. Paste or type text into the text area (minimum 5 words)
2. Select a summarization model from the dropdown
3. Adjust the summary length using the slider
4. Click "Summarize" to generate the summary
5. View statistics in the expandable section

## Models Overview

| Model | Algorithm Type | Best For |
|-------|---|---|
| LSA | Singular Value Decomposition | Academic/Technical texts |
| Luhn | TF-IDF scoring | General purpose |
| LexRank | Graph-based ranking | News articles |
| TextRank | Graph-based ranking | General content |

## Technologies Used

- **Streamlit**: Web framework for data apps
- **Sumy**: Text summarization library
- **NLTK**: Natural Language Toolkit

## Error Handling

The application includes comprehensive error handling for:
- Empty text input
- Insufficient text length (< 5 words)
- Summarization failures
- Invalid model selection

## Logging

Application logs are configured to INFO level. Check console output for detailed execution information.

## Performance Notes

- Summarization speed depends on text length and selected model
- Optimal performance for texts between 100-5000 words
- For very large texts, consider breaking them into smaller chunks

## Future Enhancements

- [ ] Multi-language support
- [ ] Document upload functionality
- [ ] Batch summarization
- [ ] Export summary to PDF
- [ ] Custom model training
- [ ] API integration

## License

MIT License - Feel free to use this project for personal and commercial purposes.

## Author

Abdelrhman Samy

## Support

For issues or feature requests, please contact the developer.
