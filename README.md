# Fake Account Detection

This project is designed to detect fake accounts using a machine learning model. It leverages a Random Forest classifier trained on user data to predict the likelihood of an account being fake.

## Tech Stack
- **Python**
- **scikit-learn** (Random Forest)
- **pandas**
- **Jupyter Notebook**
- **pickle** (for model serialization)

## Project Structure
- `app.py`: Main application script (likely for running predictions or serving the model)
- `randomforest.ipynb`: Jupyter notebook for data analysis, model training, and evaluation
- `fake_account_model.pkl`: Trained Random Forest model
- `lang_dict.pkl`: Pickled language dictionary (used for feature engineering)
- `users.csv`, `fusers.csv`: Datasets containing user information
- `requirements.txt`: List of required Python packages

## How to Run the Project

1. **Clone the repository or download the project files.**

2. **Install dependencies:**
   Open a terminal in the project directory and run:
   ```powershell
   pip install -r requirements.txt
   ```

3. **(Optional) Explore and retrain the model:**
   - Open `randomforest.ipynb` in Jupyter Notebook to explore the data, retrain, or modify the model.

4. **Run the application:**
   - If `app.py` is a script for predictions or serving the model, run:
   ```powershell
   python app.py
   ```
   - Follow any prompts or instructions in the terminal.

## Description
This project aims to identify fake accounts by analyzing user data and applying a machine learning model. The Random Forest classifier is trained on features extracted from the provided datasets. The model and supporting artifacts are saved as `.pkl` files for easy reuse. You can use the notebook to retrain or improve the model, and the main script to make predictions on new data.

---
Feel free to modify or extend the project as needed for your use case!