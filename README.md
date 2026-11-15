# Hotel Guest Churn Prediction: Who Will Cancel Their Booking?

## About the project
Hotels lose money when guests cancel their bookings. This project uses
machine learning to predict which bookings are likely to be cancelled
(guest churn), so hotel managers can plan overbooking and deposit rules
better.

This repository covers Stages 1-3: problem formulation, dataset selection,
and data understanding and cleaning.

## Team
| Name | Student ID |
|---|---|
| Safa Fahad | h00535847 |
| Mariam Saeed | h00535321 |
| Huda Mohammed | h00535168 |

## Dataset
- Name: Hotel Booking Demand
- Source: https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand
- Size: 119,390 rows and 32 columns (raw), 87,207 rows after cleaning
- Target variable: `is_canceled` (0 = not cancelled, 1 = cancelled)
- Licence: Attribution 4.0 International (CC BY 4.0)

## What we did
- Explored the data: size, data types, target distribution and quality problems
- Found missing values, duplicates, inconsistent labels and outliers
- Cleaned the data: removed duplicates and impossible records, fixed labels,
  handled missing values, and flagged unusual but possible values
- Compared the data before and after cleaning

## Files
- `01_data_understanding.ipynb`: full code with outputs
- `hotel_bookings.csv`: raw dataset

## Tools
Python, Pandas, NumPy, Matplotlib, Seaborn, Google Colab
