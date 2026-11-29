# Tamil Nadu Agriculture – Crop Production and Yield Analysis Using Tableau

## 1. Project Overview

This project focuses on analyzing agricultural crop production data from Tamil Nadu using Tableau. The objective is to explore crop production patterns, compare district-wise agricultural performance, identify major crops, and understand seasonal production trends through interactive visualizations.

## 2. Objectives

- Analyze agricultural production trends across different years.
- Compare crop production among districts in Tamil Nadu.
- Identify the top 10 crops based on production.
- Compare agricultural area across different crops.
- Analyze production across Kharif, Rabi, and Whole Year seasons.
- Calculate crop yield using production and cultivated area.
- Present meaningful insights through charts and a dashboard.

## 3. Dataset Description

**Dataset Name:** Tamilnadu Crop-production

**Source:** Kaggle  
**Original Data Source:** data.gov.in

**Dataset Details:**
- Total Records: 13,547
- Total Columns: 7
- Number of Districts: 31
- Number of Crops: 87
- Seasons: Kharif, Rabi, Whole Year
- Year Range: 1997–2013

### Dataset Attributes

| Column | Description |
|---|---|
| State_Name | State name |
| District_Name | District name |
| Crop_Year | Year of crop production |
| Season | Agricultural season |
| Crop | Name of the crop |
| Area | Area cultivated |
| Production | Crop production quantity |

## 4. Data Preparation

The dataset was imported into Tableau and prepared for visualization.

The following steps were performed:

- Checked the data types of all columns.
- Verified missing values and duplicate records.
- Identified 281 missing values in the Production column.
- Retained missing production values as NULL instead of replacing them with zero.
- Created calculated fields for crop yield, year date, and production status.

### Calculated Field – Crop Yield

Crop yield was calculated using:

`Production / Area`

The calculation was performed only when Production was available and Area was greater than zero.

## 5. Visualizations Created

Six visualizations were developed using Tableau.

### 1. Production Trend
A line chart representing agricultural production trends across different years from 1997 to 2013.

### 2. District Production
A horizontal bar chart comparing total agricultural production across Tamil Nadu districts.

### 3. Top 10 Crops
A bar chart identifying the top 10 crops based on total production.

### 4. Crop-wise Area Comparison
A bar chart comparing cultivated area among the top 10 crops based on area.

### 5. Season-wise Agricultural Production Analysis
A bar chart comparing agricultural production across Kharif, Rabi, and Whole Year seasons.

### 6. Season-wise Production Share
A pie chart representing the distribution of agricultural production across the three seasons.

## 6. Dashboard

All six visualizations were combined into a single Tableau dashboard titled:

**Tamil Nadu Agriculture Analysis**

The dashboard provides an overview of:
- Year-wise production trends.
- District-level production comparisons.
- Major crop production.
- Crop-wise cultivated area.
- Seasonal production patterns.
- Seasonal production distribution.

## 7. Key Observations

- Rice has the highest cultivated area among the top 10 crops displayed in the crop-area comparison.
- Coconut has a significant production value in the dataset.
- Agricultural production varies across districts, crops, and seasons.
- The dataset contains missing production values that need to be considered during analysis.

## 8. Tools and Technologies Used

- Tableau – Data visualization and dashboard development.
- Microsoft Excel / CSV – Dataset handling.
- GitHub – Project documentation and version control.

## 9. Project Files

- Tableau Packaged Workbook (.twbx)
- README.md
- Dashboard and visualization screenshots (where included)

## 10. Learning Outcomes

Through this task, I gained practical experience in:

- Connecting and preparing datasets in Tableau.
- Understanding data types and missing values.
- Creating calculated fields.
- Developing line charts, bar charts, and pie charts.
- Applying sorting, labels, and formatting.
- Designing a dashboard by combining multiple worksheets.
- Presenting agricultural data through visual analysis.

---

**Project:** Tamil Nadu Agriculture – Crop Production and Yield Analysis Using Tableau  
**Internship:** iNeuBytes Internship  
**Task:** Task 1 – Basic Data Visualization
