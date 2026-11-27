
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.title("Hotel Booking Cancellation Prediction")

st.success("Streamlit is working!")

try:
    model_path = Path(__file__).parent / "hotel_model.joblib"

    model = joblib.load(model_path)

    st.success("Random Forest model loaded successfully!")

    st.subheader("Model Features")
    st.write(list(model.feature_names_in_))

except Exception as e:
    st.error("Model loading failed")
    st.exception(e)

   %%writefile app.py

import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(
    page_title="Hotel Booking Cancellation Prediction",
    page_icon="🏨",
    layout="wide"
)

st.title("🏨 Hotel Booking Cancellation Prediction")

st.write(
    "Enter the hotel booking details to estimate "
    "the risk of cancellation."
)

@st.cache_resource
def load_model():
    path = Path(__file__).parent / "hotel_model.joblib"
    return joblib.load(path)

model = load_model()

st.divider()
st.subheader("Booking Information")

with st.form("booking_form"):

    col1, col2 = st.columns(2)

    with col1:
        hotel = st.selectbox(
            "Hotel Type",
            ["City Hotel", "Resort Hotel"]
        )

        lead_time = st.number_input(
            "Lead Time (Days)",
            min_value=0, value=30
        )

        total_guests = st.number_input(
            "Total Guests",
            min_value=1, value=2
        )

        total_nights = st.number_input(
            "Total Nights",
            min_value=0, value=3
        )

        adr = st.number_input(
            "Average Daily Rate",
            min_value=0.0, value=100.0
        )

        deposit_type = st.selectbox(
            "Deposit Type",
            ["No Deposit", "Non Refund", "Refundable"]
        )

    with col2:
        market_segment = st.selectbox(
            "Market Segment",
            ["Online TA", "Offline TA/TO", "Direct",
             "Corporate", "Groups", "Complementary",
             "Aviation"]
        )

        arrival_date_month = st.selectbox(
            "Arrival Month",
            ["January", "February", "March", "April",
             "May", "June", "July", "August",
             "September", "October", "November",
             "December"]
        )

        reserved_room_type = st.selectbox(
            "Reserved Room Type",
            ["A", "B", "C", "D", "E", "F", "G",
             "H", "P", "L"]
        )

        customer_type = st.selectbox(
            "Customer Type",
            ["Transient", "Transient-Party",
             "Contract", "Group"]
        )

        previous_cancellations = st.number_input(
            "Previous Cancellations",
            min_value=0, value=0
        )

        previous_bookings_not_canceled = st.number_input(
            "Previous Non-Cancelled Bookings",
            min_value=0, value=0
        )

    submitted = st.form_submit_button(
        "Predict Cancellation"
    )

if submitted:

    input_data = pd.DataFrame([{
        "lead_time": lead_time,
        "total_guests": total_guests,
        "total_nights": total_nights,
        "adr": adr,
        "previous_cancellations": previous_cancellations,
        "previous_bookings_not_canceled":
            previous_bookings_not_canceled,
        "hotel": hotel,
        "deposit_type": deposit_type,
        "market_segment": market_segment,
        "arrival_date_month": arrival_date_month,
        "reserved_room_type": reserved_room_type,
        "customer_type": customer_type
    }])

    input_data = input_data[
        list(model.feature_names_in_)
    ]

    try:
        prediction = model.predict(input_data)[0]
        positive_index = list(model.classes_).index(1)
        probability = model.predict_proba(
            input_data
        )[0][positive_index]

        st.divider()
        st.subheader("Prediction Results")

        st.metric(
            "Estimated Cancellation Risk",
            f"{probability * 100:.1f}%"
        )

        st.progress(float(probability))

        if prediction == 1:
            st.warning("Booking is likely to be cancelled.")
            st.write(
                "Recommendation: Contact the guest "
                "to confirm their reservation."
            )
        else:
            st.success("Booking is unlikely to be cancelled.")
            st.write(
                "Recommendation: Continue normal "
                "reservation management."
            )

        st.caption(
            "Predictions are estimates, not guarantees. "
            "The risk score may not be calibrated. "
            "Use the results to support human decisions."
        )

    except Exception as e:
        st.error("Prediction failed.")
        st.exception(e)

st.divider()
st.caption("CDS4003 – Data Science Final Project")
