Customer Segmentation Analysis

Project Overview

This project focuses on analyzing customer purchasing behavior and grouping customers into different segments based on their spending patterns.

Objective

The main objective is to identify High Value, Medium Value, and Low Value customers using Python data analysis.

Technologies Used

- Python
- Pandas
- Matplotlib

Dataset Details

- Total Records: 500
- Total Columns: 15
- Missing Values: 89
- Missing Customer IDs: 3

Data Analysis Performed

- Dataset structure analysis
- Missing value analysis
- Customer-wise purchase count
- Total customer spending
- Average order value
- Last purchase date
- Customer recency calculation
- Spending-based customer segmentation

Customer Segmentation Results

Customer Segment| Number of Customers
High Value| 55
Medium Value| 57
Low Value| 55

Average Spending by Segment

Segment| Average Spending
High Value| 12868.06
Medium Value| 6104.29
Low Value| 2073.93

Methodology

Customers were grouped using Customer_ID. Total spending and purchase behavior were calculated for each customer. Customers were then classified into three segments using spending quantiles.

Project Output

- customer_segments.csv
- customer_segments.png
- segment_spending.png
- customer_segmentation_output.txt

Important Note

The dataset contains duplicate records that were not removed before segmentation. Therefore, the results are preliminary and may include inflated customer spending values.

Conclusion

This project demonstrates how Python can be used to analyze customer behavior and identify different spending groups to support business decisions.
