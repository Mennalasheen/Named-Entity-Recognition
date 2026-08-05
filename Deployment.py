import os
import bcrypt
import torch
import streamlit as st
import base64




from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification

)

# ==================================================
# CONFIG
# ==================================================

MODEL_PATH = "bert-ner-model"
CREDENTIALS_FILE = "credentials.txt"

id2label = {
    0: "O",
    1: "B-PER",
    2: "I-PER",
    3: "B-ORG",
    4: "I-ORG",
    5: "B-LOC",
    6: "I-LOC",
    7: "B-MISC",
    8: "I-MISC"
}

label2id = {v: k for k, v in id2label.items()}

# ==================================================
# PAGE CONFIG
# ==================================================

st.set_page_config(
    page_title="Named Entity Recognition",
    page_icon="🏦",
    layout="centered"
)

# ==================================================
# LOAD MODEL
# ==================================================

@st.cache_resource
def load_model():

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH
    )

    model = AutoModelForTokenClassification.from_pretrained(
        MODEL_PATH
    )

    model.eval()

    return tokenizer, model


tokenizer, model = load_model()

    

# ==================================================
# PASSWORD FUNCTIONS
# ==================================================

def hash_password(password):

    return bcrypt.hashpw(
        password.encode("utf-8"),
        bcrypt.gensalt()
    ).decode("utf-8")


def check_password(password, hashed):

    return bcrypt.checkpw(
        password.encode("utf-8"),
        hashed.encode("utf-8")
    )
# ==================================================
# Background Image
# ==================================================

def set_background(image_file):

    with open(image_file, "rb") as f:
        encoded = base64.b64encode(
            f.read()
        ).decode()

    st.markdown(
        f"""
        <style>

        .stApp {{
            background-image: url(
                "data:image/jpg;base64,{encoded}"
            );
            background-size: cover;
            background-position: center;
            background-repeat: no-repeat;
            background-attachment: fixed;
        }}

        </style>
        """,
        unsafe_allow_html=True
    )
# ==================================================
# SIGNUP
# ==================================================

def signup(username, password):

    if os.path.exists(CREDENTIALS_FILE):

        with open(CREDENTIALS_FILE, "r") as f:

            for line in f:

                existing_user = line.strip().split(",")[0]

                if existing_user == username:

                    st.error(
                        "Username already exists."
                    )
                    return

    hashed_password = hash_password(password)

    with open(CREDENTIALS_FILE, "a") as f:

        f.write(
            f"{username},{hashed_password}\n"
        )

    st.success(
        "Account created successfully."
    )

# ==================================================
# LOGIN
# ==================================================

def login(username, password):

    if not os.path.exists(CREDENTIALS_FILE):

        st.error(
            "No users found. Please sign up first."
        )
        return

    with open(CREDENTIALS_FILE, "r") as f:

        rows = f.readlines()

    for row in rows:

        user, password_hash = (
            row.strip().split(",")
        )

        if (
            user == username
            and check_password(
                password,
                password_hash
            )
        ):

            st.session_state[
                "authenticated"
            ] = True

            st.session_state[
                "username"
            ] = username

            st.success(
                "Login successful."
            )

            st.rerun()

    st.error(
        "Invalid username or password."
    )

# ==================================================
# Seletion Page
# ==================================================
def show_selection_page():
    set_background(
        "NER_Background.png"
    )
    st.title("Named Entity Recognition")
    st.markdown("""
<style>

h1 {
    color: #B89B72 !important;
    font-weight: 700 !important;
}

</style>
""", unsafe_allow_html=True)
    st.write(
        f"### Welcome, {st.session_state['username']}"
    )

    st.markdown("---")

    st.subheader("Choose an Option")

    col1, col2 = st.columns(2)

    with col1:

        if st.button(
            "ℹ️ App Information",
            use_container_width=True
        ):
            st.session_state["page"] = "info"
            st.rerun()

    with col2:

        if st.button(
            "🔍 Recognize Entities",
            use_container_width=True
        ):
            st.session_state["page"] = "classification"
            st.rerun()

    st.markdown("---")

    if st.button("Logout"):
        logout()

# ==================================================
# App_Info Page
# ==================================================
def show_info_page():

    set_background("NER_Background.png")

    col1, col2 = st.columns(2)

    with col1:
        if st.button("⬅ Back"):
            st.session_state["page"] = "selection"
            st.rerun()

    with col2:
        if st.button("Logout"):
            logout()

    st.markdown(
        """
        <div class="main-card">

        <h1 style="text-align:center; color:#0F4C75;">
        🏷️ Named Entity Recognition
        </h1>

        <p style="font-size:18px; text-align:justify;">

        <b>Named Entity Recognition (NER)</b> is a Natural Language Processing (NLP)
        task that automatically identifies and classifies important entities within
        unstructured text. Instead of simply understanding the meaning of a sentence,
        an NER model recognizes specific real-world entities such as people,
        organizations, locations, and other meaningful terms.

        <br><br>

        This application is powered by a fine-tuned <b>BERT-based Token Classification</b>
        model trained to recognize and label entities in text using the IOB
        (Beginning, Inside, Outside) tagging scheme.

        <br><br>

        <b>The application can identify the following entity types:</b>

        <ul>
            <li>👤 <b>PER</b> – Person names</li>
            <li>🏢 <b>ORG</b> – Organizations and institutions</li>
            <li>📍 <b>LOC</b> – Countries, cities, and geographical locations</li>
            <li>🏷️ <b>MISC</b> – Miscellaneous entities such as nationalities, events, and products</li>
        </ul>

        <b>How it works:</b>

        <ul>
            <li>Enter any English sentence or paragraph.</li>
            <li>The BERT model analyzes every token in the text.</li>
            <li>Each token is assigned an entity label.</li>
            <li>The detected entities are highlighted and displayed with their corresponding categories.</li>
        </ul>

        This tool can be used for information extraction, document analysis,
        search enhancement, chatbot systems, and many other Natural Language
        Processing applications.

        </p>

        </div>
        """,
        unsafe_allow_html=True,
    )
# ==================================================
# LOGOUT
# ==================================================

def logout():

    st.session_state["authenticated"] = False
    st.session_state["username"] = None
    st.session_state["page"] = "selection"

    st.rerun()

# ==================================================
# PREDICTION
# ==================================================
def predict_entities(text):

    inputs = tokenizer(
        text.split(),                  # Split into words
        is_split_into_words=True,
        return_tensors="pt",
        truncation=True
    )

    with torch.no_grad():
        outputs = model(**inputs)

    predictions = torch.argmax(outputs.logits, dim=2)[0]

    word_ids = inputs.word_ids()

    entities = []
    previous_word = None

    words = text.split()

    for pred, word_id in zip(predictions, word_ids):

        if word_id is None:
            continue

        if word_id == previous_word:
            continue

        previous_word = word_id

        entities.append({
            "word": words[word_id],
            "entity": id2label[pred.item()]
        })

    return entities

# ==================================================
# LOGIN PAGE
# ==================================================

def show_login_signup_page():
    set_background("NER_Background.png")

    st.title(
        "🏦 Consumer Complaint Classification"
    )

    page = st.sidebar.radio(
        "Navigation",
        ["Login", "Signup"]
    )

    if page == "Login":

        st.subheader(
            "Login"
        )

        username = st.text_input(
            "Username"
        )

        password = st.text_input(
            "Password",
            type="password"
        )

        if st.button(
            "Login"
        ):

            login(
                username,
                password
            )

    else:

        st.subheader(
            "Create Account"
        )

        username = st.text_input(
            "Username"
        )

        password = st.text_input(
            "Password",
            type="password"
        )

        confirm_password = st.text_input(
            "Confirm Password",
            type="password"
        )

        if st.button(
            "Signup"
        ):

            if password != confirm_password:

                st.error(
                    "Passwords do not match."
                )

            else:

                signup(
                    username,
                    password
                )

# ==================================================
# MAIN APP PAGE
# ==================================================
def show_prediction_page():
    set_background("NER_Background.png")

    st.title("🏷️ Named Entity Recognition")

    col1, col2, col3 = st.columns([1, 4, 1])

    with col1:
        if st.button("⬅ Back"):
            st.session_state["page"] = "selection"
            st.rerun()

    with col3:
        if st.button("Logout"):
            logout()

    st.markdown("---")

    text = st.text_area(
        "Enter Text",
        height=250,
        placeholder="""
Example:

Barack Obama was born in Hawaii and served as the President of the United States.
He worked with Microsoft before visiting London.
"""
    )

    if st.button("Recognize Entities"):

        if not text.strip():

            st.warning("Please enter some text.")

            return

        entities = predict_entities(text)

        colors = {
            "PER": "#4CAF50",
            "ORG": "#2196F3",
            "LOC": "#FF9800",
            "MISC": "#9C27B0"
        }

        st.subheader("🔍 Detected Entities")

        for entity in entities:

            word = entity["word"]
            tag = entity["entity"]

            if tag == "O":
                continue

            entity_type = tag.split("-")[1]

            st.markdown(
                f"""
                <div style="
                    display:flex;
                    justify-content:space-between;
                    align-items:center;
                    margin-bottom:12px;
                    padding:12px 18px;
                    background:white;
                    border-radius:12px;
                    box-shadow:0px 2px 8px rgba(0,0,0,0.15);
                ">

                <span style="
                    font-size:22px;
                    font-weight:bold;
                    color:#222;
                ">
                {word}
                </span>

                <span style="
                    background:{colors[entity_type]};
                    color:white;
                    padding:6px 18px;
                    border-radius:30px;
                    font-size:16px;
                    font-weight:bold;
                ">
                {tag}
                </span>

                </div>
                """,
                unsafe_allow_html=True
            )

        #found_entity = False
        #for entity in entities:

         #   if entity["entity"] != "O":

          #      found_entity = True

           #     st.success(
            #        f"{entity['word']}  →  {entity['entity']}"
             #   )

        #if not found_entity:

         #   st.info("No named entities were found in the text.")

# ==================================================
# SESSION STATE
# ==================================================

if "authenticated" not in st.session_state:

    st.session_state[
        "authenticated"
    ] = False

if "username" not in st.session_state:

    st.session_state[
        "username"
    ] = None

if "page" not in st.session_state:
    st.session_state["page"] = "selection"

# ==================================================
# MAIN
# ==================================================

if not st.session_state["authenticated"]:

    show_login_signup_page()

else:

    if st.session_state["page"] == "selection":

        show_selection_page()

    elif st.session_state["page"] == "info":

        show_info_page()

    elif st.session_state["page"] == "classification":

        show_prediction_page()