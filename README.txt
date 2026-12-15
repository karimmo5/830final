# Visualizing and Analyzing Animal Shelter Data using RBF and PCA

## Project Information

This project is designed to analyze the Austin Animal Shelter's 2026 intake and outcome data from January 2026 to October 2026, utilizing graphs, tables, RBF fitting, and PCA analysis to look for trends in the data, model and predict future intakes and outcomes, and reduce the amount of information stored on servers for animal shelters by only retaining a certain amount of principal components. The app is designed for shelter faculty who want to know what kinds of animals/operations they should prepare for, as well as attempting to anticipate future intakes and outcomes well in advance.

The data was sourced from austintexas.gov, specifically the webpages for the Austin Animal Shelter's intakes and outcomes.

Intakes: https://data.austintexas.gov/Health-and-Community-Services/Austin-Animal-Center-Intakes/pyqf-r2dc/about_data

Outcomes: https://data.austintexas.gov/Health-and-Community-Services/Austin-Animal-Center-Outcomes/gsvs-ypi7/about_data

## Setup and Running

Only streamlit is required. If streamlit is not required, open a suitable Python IDE and run

pip install streamlit

Once Streamlit is installed, download the entire repository and extract its contents into a folder. Afterwards, within a Python IDE, navigate to the folder containing the extracted files and type:

streamlit run app.py

NOTE: Do not modify the names of any of the files, especially the datasets. Doing so will cause the Streamlit application to stop working.