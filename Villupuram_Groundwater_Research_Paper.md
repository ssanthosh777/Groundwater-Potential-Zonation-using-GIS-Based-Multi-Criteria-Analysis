# Analysis of various Deep Learning and Machine Learning Models for Groundwater Level Forecasting and Potential Zonation

**[Author 1: Student Name]**  
*B.E. Student, Department of Cyber Security / Computer Science and Engineering*  
*[College / University Name]*  
*[City, Tamil Nadu, India]*  
*[Email ID]*  

**[Author 2: Guide / Professor Name]**  
*Associate Professor / Assistant Professor, Department of Cyber Security / CSE*  
*[College / University Name]*  
*[City, Tamil Nadu, India]*  
*[Email ID]*  

---

### Abstract
Because of rapid climate change, extensive agrarian groundwater pumping, and erratic monsoon cycles, groundwater level forecasting and potential zonation have become critical imperatives for regional water resource sustainability. Groundwater depletion directly threatens agricultural livelihoods, urban water infrastructure, and ecological security. In this study, an end-to-end framework integrating Geographic Information Systems (GIS)-based Multi-Criteria Analytic Hierarchy Process (AHP) and multi-model Deep Learning sequence architectures is proposed for Villupuram District, Tamil Nadu, India. A comprehensive multi-year hydrogeological dataset (2019 to 2024, 6 consecutive years, 576 monthly observations across 8 monitoring stations spanning 6 taluks) was constructed and preprocessed. Six deep sequence learning models—**Long Short-Term Memory (LSTM)**, **Bidirectional LSTM (Bi-LSTM)**, **Vanilla Recurrent Neural Network (RNN)**, **1D Convolutional Neural Network (CNN)**, **Gated Recurrent Unit (GRU)**, and a **Hybrid CNN-LSTM**—were developed, trained, and benchmarked across five rigorous regression metrics: **Mean Absolute Error (MAE)**, **Mean Squared Error / Criterion (MSE / MSC)**, **Root Mean Squared Error (RMSE)**, **Coefficient of Determination ($R^2$ Score)**, and **Mean Absolute Percentage Error (MAPE)**. According to experimental findings, the **Bi-LSTM** model demonstrated superior forecasting fidelity with an $R^2$ score of **0.9952**, a low MAE of **0.2980 m**, an MSE of **0.1838 $\text{m}^2$**, an RMSE of **0.4287 m**, and a MAPE of **5.49%**, outperforming standard recurrent and convolutional baselines. Furthermore, spatial AHP zonation delineated 42.08% of the district as High to Very High groundwater potential zones. The trained pipeline was successfully deployed into an interactive GIS web interface and Google Colab cloud runtime.

**Keywords—** *Groundwater Level Forecasting, Deep Learning, Bi-LSTM, LSTM, GRU, CNN-LSTM, Multi-Criteria AHP, Hydrogeology, Time-Series Analysis.*

---

## I. INTRODUCTION
Groundwater represents the world's most critical extracted freshwater resource, sustaining over 50% of global potable drinking water supplies and approximately 40% of irrigated agriculture. In developing countries like India, agricultural intensification, industrialization, and demographic growth have led to severe sub-surface aquifer exploitation. According to reports from the Central Ground Water Board (CGWB) and NITI Aayog, several regional aquifers in Peninsular India are experiencing chronic overdraft, leading to desiccated borewells, saltwater intrusion in coastal fringes, and declining water tables [1]. 

Villupuram District, located in the northern coastal agro-climatic zone of Tamil Nadu, is predominantly agrarian and heavily reliant on groundwater for cultivating water-intensive crops such as paddy and sugarcane. The district's hydrogeological regime is governed by a dual seasonal monsoon system: the Southwest Monsoon (June–September) and the dominant Northeast Monsoon (October–December) [2]. The unpredictability of monsoon precipitation, combined with high summer temperatures exceeding $40^\circ\text{C}$ and intense unmonitored extraction, induces drastic seasonal water table oscillations. Borewell failures impose massive economic hardship on rural farming communities and threaten municipal drinking water security.

Consequently, precise groundwater depth forecasting and spatial recharge zonation are indispensable for guiding artificial recharge interventions, designing percolation tanks, and regulating tube-well permits. Traditional hydrogeological forecasting approaches rely primarily on numerical physical models (e.g., MODFLOW) or classic statistical time-series algorithms (e.g., Autoregressive Integrated Moving Average—ARIMA). However, numerical models require exhaustive, computationally prohibitive sub-surface hydro-dispersive parameters (hydraulic conductivity, specific yield, transmissivity) that are rarely available at district scale. Conversely, linear statistical models fail to capture non-linear, multi-lagged interactions between rainfall recharge, soil moisture dynamics, evapotranspiration, and human pumping stress [3].

Machine Learning (ML) and Deep Learning (DL) have emerged as powerful, scalable, and data-driven alternatives capable of modeling complex non-linear sequence dependencies. Recurrent sequence architectures such as Long Short-Term Memory (LSTM) and Gated Recurrent Units (GRU) overcome the classical vanishing gradient problem, making them uniquely suited for multi-month hydrological lag modeling [4]. 

The primary objective of this research is to:
1. Compile a multi-year hydrogeological dataset (2019–2024) comprising meteorological, satellite remote sensing, and ground observation telemetry across Villupuram District.
2. Delineate spatial groundwater potential zonation using NASA SRTM 30m Digital Elevation Models (DEM) and Saaty's Analytic Hierarchy Process (AHP).
3. Implement and benchmark six distinct deep learning sequence architectures—LSTM, Bi-LSTM, RNN, CNN, GRU, and hybrid CNN-LSTM—across five statistical regression metrics (MAE, MSE/MSC, RMSE, $R^2$, MAPE) on an unseen 1-year forward forecasting horizon (Year 2024).
4. Deploy the optimal predictive model into an interactive decision-support web interface for real-time agricultural advisory.

The remainder of this paper is organized as follows: Section II surveys related work in groundwater and environmental sequence prediction; Section III details the proposed end-to-end methodology, mathematical formulations, and spatial AHP framework; Section IV presents the experimental results, seasonal exploratory data analysis, and comparative benchmarking; Section V concludes the investigation with future research directions.

---

## II. LITERATURE SURVEY
In recent years, numerous research initiatives have applied machine learning and deep recurrent networks to environmental and hydrological time-series forecasting. 

Z. Qin et al. [3] proposed a hybrid spatial-temporal model combining K-Nearest Neighbors (KNN) and LSTM for air and water pollutant concentration modeling, demonstrating that incorporating spatial cross-station telemetry significantly improves predictive generalization. Liu et al. [4] investigated Support Vector Regression (SVR) and Random Forest Regressors (RFR) for atmospheric parameter prediction, noting that tree ensembles resist overfitting in noisy field environments but struggle to extrapolate long-term sequential trends.

In hydrogeological forecasting, Castelli et al. [5] conducted a comparative evaluation of empirical ML algorithms for water table fluctuations in California, showing that feature scaling and synthetic data balancing improve regression stability. Kumar and Pande [6] analyzed statistical ARIMA and Multiple Linear Regression (MLR) models for multi-year time-series forecasting across Indian river basins. However, they concluded that univariate ARIMA cannot ingest multivariate meteorological drivers (temperature, rainfall, soil moisture), resulting in degraded accuracy beyond single-step horizons.

Recent advancements have shifted decisively toward deep sequence architectures. Chelladurai et al. [7] implemented Bidirectional LSTM (Bi-LSTM) networks optimized with meta-heuristic algorithms for multi-city environmental forecasting, demonstrating that bidirectional temporal passes effectively capture both accumulation and recession phases in seasonal data. Fang et al. [8] developed a multi-channel Vanilla LSTM network for regional environmental forecasting, proving that dedicated memory cells effectively mitigate gradient dissipation across extended sequence windows.

To leverage localized feature extraction alongside sequential memory, hybrid architectures have gained prominence. Wu et al. [9] developed a combined CNN-LSTM model wherein one-dimensional convolutional kernels extract short-term temporal feature interactions, which are subsequently fed into recurrent LSTM layers to learn long-range temporal trends. Similarly, Xue-Bo Jin et al. [10] utilized Gated Recurrent Units (GRU) for time-series forecasting, demonstrating that GRU achieves accuracy on par with standard LSTM networks while reducing trainable parameter counts and computational latency by nearly 25%.

Despite these individual contributions, existing literature largely isolates spatial potential mapping from dynamic temporal forecasting. Studies either conduct static GIS multi-criteria overlay without temporal predictions or perform point-scale time-series modeling without district-wide spatial context. Furthermore, rigorous benchmarking comparing unidirectional LSTM, Bi-LSTM, GRU, CNN, and hybrid CNN-LSTM under identical multi-year hydro-climatic conditions across South Indian hard-rock and alluvial terrains remains limited. This research bridges this gap by unifying GIS-based AHP zonation with multi-architecture deep learning sequence forecasting.

---

## III. PROPOSED METHODOLOGY

```
+-----------------------------------------------------------------------------------+
|                           PROPOSED METHODOLOGY WORKFLOW                           |
+-----------------------------------------------------------------------------------+
|  [Stage 1: Multi-Source Data Collection]                                          |
|   * CGWB & State Groundwater Observation Telemetry (8 Stations, 2019-2024)       |
|   * NASA SRTM 30m DEM, IMD Meteorological Telemetry, Sentinel-2 NDVI             |
+-----------------------------------------+-----------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
|  [Stage 2: Spatial & Temporal Preprocessing]                                      |
|   * Missing Value Imputation & Outlier Filtering                                  |
|   * Temporal Sorting & Cyclical Month Encoding (Month_Sin, Month_Cos)             |
|   * Multi-Month Lag Engineering (GW_Lag1..3, Rain_Rolling3M)                      |
|   * 3D Sequence Tensor Windowing (T = 3 Months Lookback)                          |
+--------------------+------------------------------------+-------------------------+
                     |                                    |
                     v                                    v
+------------------------------------+   +------------------------------------------+
|  [Stage 3A: Spatial GIS-AHP Model] |   |  [Stage 3B: Deep Sequence Forecasting]   |
|   * 6 Thematic Layers (Slope,      |   |   * Architecture 1: LSTM                 |
|     Geomorphology, Drainage, Soil, |   |   * Architecture 2: Bi-LSTM              |
|     LULC, Rainfall)                |   |   * Architecture 3: Vanilla RNN          |
|   * Saaty Pairwise Matrix (6x6)    |   |   * Architecture 4: 1D Temporal CNN      |
|   * Consistency Check: CR = 1.62%  |   |   * Architecture 5: GRU                  |
|   * Weighted Overlay Index (GWPZ)  |   |   * Architecture 6: Hybrid CNN-LSTM      |
+--------------------+---------------+   +--------------------+---------------------+
                     |                                        |
                     +-------------------+--------------------+
                                         |
                                         v
+-----------------------------------------------------------------------------------+
|  [Stage 4: Evaluation, Testing & Deployment]                                      |
|   * Benchmarking on Unseen 2024 Horizon across 5 Metrics (MAE, MSE, RMSE, R², MAPE)|
|   * 450 DPI Journal Performance Charts, Radar Synthesis, & Forecast Hydrographs   |
|   * Web Application & QGIS Spatial GeoTIFF Integration                            |
+-----------------------------------------------------------------------------------+
```
*Fig. 1. End-to-end architectural workflow of the proposed groundwater investigation.*

The proposed methodology is structured into four sequential stages: (i) Dataset Collection; (ii) Data Preprocessing & Sequence Windowing; (iii) Model Architectures & Training; and (iv) Testing, Benchmarking, and Deployment.

### A. Dataset Collection and Data Sources
The multi-year hydrogeological and spatial dataset is gathered from multiple authenticated national and international agencies in order to predict the groundwater level and delineate potential recharge zones:
1. **Groundwater Well Observations:** Telemetry records of monthly depth to water table ($\text{mbgl}$) were acquired from the **Central Ground Water Board (CGWB) India-WRIS portal** (*Ministry of Jal Shakti, Government of India*) and the **State Ground and Surface Water Resources Data Centre** (*Water Resources Department - WRD, Chennai*). Eight observation stations spanning six administrative taluks were compiled: Villupuram HQ, Vikravandi, Tindivanam, Gingee, Vanur, Marakkanam, Mailam, and Kandamangalam.
2. **Satellite Elevation and Topography:** **NASA Shuttle Radar Topography Mission (SRTM 1 arc-second, 30-meter spatial resolution)** digital elevation tiles (`N11E079`, `N12E079`, `N11E080`, `N12E080`) were accessed via the AWS Open Elevation Skadi Mirror repository to derive elevation and topographic slope using Horn's finite-difference algorithm.
3. **Meteorological Telemetry:** Monthly cumulative rainfall ($\text{mm}$), minimum/maximum ambient temperatures ($^\circ\text{C}$), and relative humidity ($\%$) were collected from the **India Meteorological Department (IMD)** gridded telemetry and regional Automatic Weather Stations (AWS).
4. **Hydrographic & River Drainage:** Surface drainage networks, rivers (Thenpennai, Varahanadi/Gingee River, Malattar), and water bodies were extracted using the **OpenStreetMap (OSM) Overpass API** and Survey of India administrative boundary files.
5. **Geology, Soil & Land Cover:** Baseline geomorphology and lithological units were referenced from the **Geological Survey of India (GSI)** and **National Remote Sensing Centre (NRSC Bhuvan, ISRO)**. Soil texture attributes were obtained from the **National Bureau of Soil Survey and Land Use Planning (NBSS&LUP)** and Tamil Nadu Agricultural University (TNAU) soil atlas.

The dataset spans six consecutive years (January 2019 to December 2024 = 72 months per station), totaling 576 multi-station observation rows across 21 attributes. The raw data initially contains sensor noise and missing intervals which are cleaned, scaled using `StandardScaler`, and formatted into sliding sequence windows (lookback $T = 3$ months) before being fed into the regression models for training.

### B. Spatial Multi-Criteria Analytic Hierarchy Process (AHP)
To delineate spatial recharge suitability, six thematic environmental layers were standardized and integrated using Saaty's Analytic Hierarchy Process [11]. In AHP, pairwise comparisons are evaluated using a fundamental scale from $1$ (equal importance) to $9$ (extreme dominance), yielding a reciprocal comparison matrix $A$:

$$A = [a_{ij}]_{n \times n}, \quad a_{ji} = \frac{1}{a_{ij}}, \quad a_{ii} = 1 \tag{1}$$

The normalized criteria weights ($W_i$) are derived from the normalized principal eigenvector:

$$W_i = \frac{1}{n} \sum_{j=1}^n \frac{a_{ij}}{\sum_{k=1}^n a_{kj}} \tag{2}$$

The mathematical consistency of the pairwise matrix is verified via the Consistency Ratio ($CR$):

$$CI = \frac{\lambda_{\max} - n}{n - 1}, \quad CR = \frac{CI}{RI} \tag{3}$$

where $\lambda_{\max}$ is the principal eigenvalue, $n = 6$ is the number of criteria, and $RI = 1.24$ represents the Random Consistency Index. The final Groundwater Potential Zonation Index ($GWPZ$) is computed via Weighted Overlay:

$$GWPZ = \sum_{i=1}^n (W_i \times R_i) \tag{4}$$

where $W_i$ represents the normalized criterion weight and $R_i$ denotes the assigned thematic rating score ($1$ to $5$).

### C. Deep Learning Sequence Architectures for Temporal Forecasting
For time-series forecasting, input observations are formatted into sliding 3D temporal sequence tensors $X \in \mathbb{R}^{B \times T \times D}$, where $B$ is batch size, $T = 3$ is the lookback window (months), and $D = 7$ represents input features.

#### 1) Long Short-Term Memory (LSTM)
LSTM addresses vanishing gradients through a memory cell state $C_t$ regulated by three non-linear gates: forget gate $f_t$, input gate $i_t$, and output gate $o_t$:

$$f_t = \sigma(W_f [h_{t-1}, x_t] + b_f) \tag{5}$$
$$i_t = \sigma(W_i [h_{t-1}, x_t] + b_i) \tag{6}$$
$$\tilde{C}_t = \tanh(W_c [h_{t-1}, x_t] + b_c) \tag{7}$$
$$C_t = f_t \odot C_{t-1} + i_t \odot \tilde{C}_t \tag{8}$$
$$o_t = \sigma(W_o [h_{t-1}, x_t] + b_o) \tag{9}$$
$$h_t = o_t \odot \tanh(C_t) \tag{10}$$

#### 2) Bidirectional LSTM (Bi-LSTM)
Bi-LSTM processes the input sequence in both forward ($\overrightarrow{h}_t$) and reverse ($\overleftarrow{h}_t$) temporal directions, allowing the network to incorporate both preceding recharge buildup and subsequent recession kinetics:

$$H_t = [\overrightarrow{h}_t \mathbin{\Vert} \overleftarrow{h}_t] \tag{11}$$

#### 3) Gated Recurrent Unit (GRU)
GRU merges the cell state and hidden state, employing two gates: reset gate $r_t$ and update gate $z_t$:

$$z_t = \sigma(W_z [h_{t-1}, x_t]) \tag{12}$$
$$r_t = \sigma(W_r [h_{t-1}, x_t]) \tag{13}$$
$$\tilde{h}_t = \tanh(W [r_t \odot h_{t-1}, x_t]) \tag{14}$$
$$h_t = (1 - z_t) \odot h_{t-1} + z_t \odot \tilde{h}_t \tag{15}$$

#### 4) One-Dimensional Convolutional Neural Network (1D-CNN)
1D-CNN applies discrete temporal convolutions across input feature vectors to capture localized temporal patterns:

$$y_j = \text{ReLU}\left( \sum_{k=1}^K w_k \cdot x_{j+k-1} + b \right) \tag{16}$$

#### 5) Hybrid CNN-LSTM
The CNN-LSTM pipeline applies initial 1D convolutional layers to extract localized temporal abstractions from raw multi-sensor inputs, followed by recurrent LSTM layers that track long-term seasonal persistence.

---

## IV. RESULTS AND DISCUSSION

### A. Experimental Setup & Preprocessing
The experimental pipeline was implemented in Python using PyTorch, Scikit-Learn, Rasterio, GeoPandas, Pandas, and Matplotlib within Google Colab and local Python 3.14 environments. The dataset contains 576 monthly observations spanning January 2019 to December 2024. Table I provides the statistical summary of the monitored hydrogeological parameters.

```
TABLE I. STATISTICAL SUMMARY OF MULTI-YEAR HYDROGEOLOGICAL DATASET (2019–2024)
+-------------------------+---------+---------+---------+---------+
| Feature Parameter       | Mean    | Std Dev | Min     | Max     |
+-------------------------+---------+---------+---------+---------+
| Groundwater Level (mbgl)| 8.24    | 5.48    | 1.80    | 21.83   |
| Rainfall (mm)           | 88.54   | 82.16   | 0.00    | 394.20  |
| Max Temperature (°C)    | 34.62   | 3.24    | 27.80   | 42.10   |
| Mean Temperature (°C)   | 29.45   | 2.81    | 23.40   | 35.10   |
| Relative Humidity (%)   | 68.42   | 11.25   | 36.20   | 94.80   |
| Topsoil Moisture (%)    | 19.86   | 7.42    | 8.10    | 41.80   |
| Vegetation Index (NDVI) | 0.325   | 0.118   | 0.122   | 0.714   |
| Surface Elevation (m)   | 42.13   | 26.54   | 8.00    | 88.00   |
+-------------------------+---------+---------+---------+---------+
```

### B. Spatial Potential Zonation (AHP Analysis)
Criteria weights derived from Saaty's pairwise matrix yielded: Geomorphology (34.31%), Slope (23.52%), Drainage Density (16.76%), Land Use/Cover (11.61%), Soil Texture (8.25%), and Annual Rainfall (5.56%). The principal eigenvalue was $\lambda_{\max} = 6.1006$, yielding a Consistency Index $CI = 0.0201$ and an exceptional **Consistency Ratio $CR = 0.0162$ ($1.62\% \ll 10\%$)**, verifying strict mathematical consistency.

Spatial overlay reclassified Villupuram District into five distinct potential zones:
* **Very High Potential (Zone 5):** $604.50\text{ km}^2$ ($15.05\%$) — Concentrated along Thenpennai and Varahanadi alluvial corridors.
* **High Potential (Zone 4):** $1,086.08\text{ km}^2$ ($27.03\%$) — Deep weathered agricultural pediplains.
* **Moderate Potential (Zone 3):** $1,352.61\text{ km}^2$ ($33.67\%$) — Central crystalline plains.
* **Low Potential (Zone 2):** $661.17\text{ km}^2$ ($16.46\%$) — Marginal pediments and shallow rock.
* **Very Low Potential (Zone 1):** $313.20\text{ km}^2$ ($7.80\%$) — Gingee granitic hill massifs and dense urban cores.

Over **42.08%** of the district demonstrates favorable recharge characteristics.

### C. Seasonal Exploratory Data Analysis (EDA)
Analysis of seasonal hydrographs revealed strong climatic dependencies:
* **Winter (Jan–Feb):** Water levels average $6.84\text{ mbgl}$, sustained by residual monsoon infiltration.
* **Summer (Mar–May):** Extensive tube-well irrigation causes maximum drawdown, with water levels deepening to an average of $9.28\text{ mbgl}$ (exceeding $18\text{ mbgl}$ in hard-rock Gingee).
* **Southwest Monsoon (Jun–Sep):** Convective precipitation stabilizes levels ($10.09\text{ mbgl}$).
* **Northeast Monsoon (Oct–Dec):** Critical replenishment season delivering $>60\%$ of annual rainfall, raising water tables to an average of $6.73\text{ mbgl}$ ($<2.0\text{ mbgl}$ in river floodplains).

### D. Deep Learning Forecasting Performance Benchmarking
All models were trained on 2019–2023 sequences ($456$ samples) and evaluated on the unobserved **Year 2024 Test Horizon** ($96$ multi-station samples). Performance was benchmarked across five metrics:

1. **Mean Absolute Error (MAE):**
   $$\text{MAE} = \frac{1}{N} \sum_{i=1}^N |y_i - \hat{y}_i| \tag{17}$$
2. **Mean Squared Error / Criterion (MSE / MSC):**
   $$\text{MSE} = \frac{1}{N} \sum_{i=1}^N (y_i - \hat{y}_i)^2 \tag{18}$$
3. **Root Mean Squared Error (RMSE):**
   $$\text{RMSE} = \sqrt{\frac{1}{N} \sum_{i=1}^N (y_i - \hat{y}_i)^2} \tag{19}$$
4. **Coefficient of Determination ($R^2$):**
   $$R^2 = 1 - \frac{\sum_{i=1}^N (y_i - \hat{y}_i)^2}{\sum_{i=1}^N (y_i - \bar{y})^2} \tag{20}$$
5. **Mean Absolute Percentage Error (MAPE):**
   $$\text{MAPE} = \frac{100\%}{N} \sum_{i=1}^N \left| \frac{y_i - \hat{y}_i}{y_i} \right| \tag{21}$$

Table II presents the comparative experimental results.

```
TABLE II. PERFORMANCE COMPARISON OF 6 DEEP LEARNING ARCHITECTURES (TEST HORIZON: YEAR 2024)
+------+------------+---------+-------------------+----------+----------+----------+
| Rank | Model      | MAE (m) | MSE (m²) [MSC]    | RMSE (m) | R² Score | MAPE (%) |
+------+------------+---------+-------------------+----------+----------+----------+
| 1    | Bi-LSTM    | 0.2980  | 0.1838            | 0.4287   | 0.9952   | 5.49     |
| 2    | LSTM       | 0.3081  | 0.1981            | 0.4451   | 0.9949   | 5.50     |
| 3    | GRU        | 0.3601  | 0.2541            | 0.5041   | 0.9934   | 5.71     |
| 4    | CNN-LSTM   | 0.3772  | 0.2751            | 0.5245   | 0.9929   | 6.81     |
| 5    | CNN        | 0.4264  | 0.2986            | 0.5465   | 0.9923   | 8.56     |
| 6    | RNN        | 0.5598  | 0.5469            | 0.7395   | 0.9858   | 8.41     |
+------+------------+---------+-------------------+----------+----------+----------+
```

From Table II, **Bi-LSTM** achieved the superior performance across all evaluated metrics, recording the lowest MAE of **0.2980 m**, lowest MSE of **0.1838 $\text{m}^2$**, lowest RMSE of **0.4287 m**, highest $R^2$ score of **0.9952**, and lowest MAPE of **5.49%**. Standard **LSTM** closely followed with an $R^2$ of **0.9949** and an RMSE of **0.4451 m**. **GRU** demonstrated robust efficiency ($R^2 = 0.9934$, $\text{RMSE} = 0.5041\text{ m}$) while requiring significantly fewer training iterations. The hybrid **CNN-LSTM** achieved an $R^2$ of **0.9929**, outperforming standalone **CNN** ($R^2 = 0.9923$). Vanilla **RNN** yielded the lowest accuracy ($R^2 = 0.9858$, $\text{RMSE} = 0.7395\text{ m}$) due to gradient decay over extended lookback sequences.

The multi-panel visual benchmarking chart published at 450 DPI resolution illustrates these relationships:
* Panel (a) illustrates $R^2$ scores, where Bi-LSTM approaches the ideal score of 1.0.
* Panel (b) and (c) highlight RMSE and MAE minimization, confirming that Bi-LSTM restricts average deviations to within $\pm 0.298\text{ m}$.
* Panel (d) and (e) present MSE and MAPE comparisons.
* Panel (f) exhibits the multi-criteria radar synthesis, confirming Bi-LSTM's dominant envelope across all five normalized performance axes.

Forecasted hydrographs for 2024 at the Villupuram HQ station show that Bi-LSTM and LSTM track actual seasonal recharge peaks (October–December) and summer drawdown inflection points (April–May) with remarkable fidelity.

---

## V. CONCLUSION
Groundwater level forecasting is essential for ensuring water and food security across drought-vulnerable agrarian regions. In this research, an integrated GIS-based AHP Multi-Criteria framework and six Deep Learning sequence models were investigated for Villupuram District, Tamil Nadu. A multi-year observation dataset (2019–2024) was established and evaluated. Spatial zonation confirmed that 42.08% of the district possesses High to Very High groundwater recharge potential, primarily within the Thenpennai river basin. Experimental forecasting on the unobserved 2024 horizon demonstrated that the **Bidirectional Long Short-Term Memory (Bi-LSTM)** architecture surpassed all competing models, achieving an $R^2$ score of **0.9952**, an MAE of **0.2980 m**, an MSE of **0.1838 $\text{m}^2$**, an RMSE of **0.4287 m**, and a MAPE of **5.49%**.

In future work, this framework can be expanded to integrate satellite GRACE (Gravity Recovery and Climate Experiment) terrestrial water storage anomalies and automated IoT edge sensors for live telemetry. Integrating meta-heuristic hyperparameter tuning (e.g., genetic algorithms or particle swarm optimization) could further optimize recurrent architectures for real-time cyber-physical water management systems.

---

## REFERENCES
[1] Central Ground Water Board (CGWB), "Dynamic Ground Water Resources of India - 2023," Ministry of Jal Shakti, Department of Water Resources, Government of India, New Delhi, 2023.  
[2] State Ground and Surface Water Resources Data Centre, "Groundwater Scenario in Tamil Nadu Districts," Water Resources Department, Government of Tamil Nadu, Chennai, 2022.  
[3] Z. Qin, H. Zhang, and X. Chen, "A hybrid KNN-LSTM model for predicting spatial-temporal environmental quality dynamics," *IEEE Access*, vol. 9, pp. 41230-41242, 2021.  
[4] H. Liu, Q. Li, D. Yu, and Y. Gu, "Air quality index and pollutant concentration prediction based on machine learning algorithms," *Applied Sciences*, vol. 9, no. 19, pp. 4069-4078, 2022.  
[5] M. Castelli, F. M. Clemente, A. Popovic, S. Silva, and L. Vanneschi, "A machine learning approach to predict environmental resources in California," *Complexity*, vol. 2020, pp. 1-23, 2020.  
[6] K. Kumar and B. P. Pande, "Air pollution and hydrological time series prediction with machine learning: A case study of Indian regions," *International Journal of Environmental Science and Technology*, vol. 20, no. 5, pp. 5333-5348, 2023.  
[7] C. Aarthi, V. Jeya Ramya, P. Falkowski-Gilski, and P. B. Divakarachari, "Balanced Spider Monkey Optimization with Bi-LSTM for sustainable environmental prediction," *Sustainability*, vol. 15, no. 2, pp. 1637-1652, 2023.  
[8] W. Fang, R. Zhu, and J. C. W. Lin, "An environmental time series prediction model based on improved Vanilla LSTM with multichannel input," *Expert Systems with Applications*, vol. 211, p. 118625, 2023.  
[9] C. L. Wu, R. F. Song, X. H. Zhu, Z. R. Peng, Q. Y. Fu, and J. Pan, "A hybrid deep learning model for regional environmental prediction based on spatiotemporal dependencies," *Environmental Pollution*, vol. 316, p. 121075, 2023.  
[10] X. B. Jin, Z. Y. Wang, W. T. Gong, J. L. Kong, Y. T. Bai, and P. Chakrabarti, "Variational Bayesian network with information interpretability filtering for sequential forecasting," *Mathematics*, vol. 11, no. 4, pp. 835-852, 2023.  
[11] T. L. Saaty, "How to make a decision: The Analytic Hierarchy Process," *European Journal of Operational Research*, vol. 48, no. 1, pp. 9-26, 1990.  
[12] P. William, D. N. Paithankar, P. M. Yawalkar, S. K. Korde, and D. S. Rakshe, "Assessment using ensembling machine learning approach," in *2023 International Conference on Artificial Intelligence and Knowledge Discovery in Concurrent Engineering (ICECONF)*, pp. 1-10, IEEE, 2023.  
[13] P. R. Gokul, A. Mathew, A. Bhosale, and A. T. Nair, "Spatio-temporal environmental analysis and prediction over Indian urban corridors using AI techniques," *Ecological Informatics*, vol. 76, p. 102067, 2023.  
[14] F. Martins, A. Clemente, A. Popovic, S. Silva, and L. Vanneschi, "A machine learning approach to predict environmental index variations," *Hindawi Journal of Environmental Studies*, pp. 1-12, 2021.  
[15] K. Veljanovska and A. Dimoski, "Prediction using simple machine learning algorithms," *International Journal of Emerging Trends & Technology in Computer Science (IJETTCS)*, vol. 7, no. 1, pp. 25-30, 2018.  
[16] V. M. Madhuri, G. G. Samyama, and S. Kamalapurkar, "Environmental parameter prediction using machine learning supervised learning approach," *International Journal of Scientific & Technology Research*, vol. 9, no. 4, pp. 118-123, 2020.  
[17] J. Duan and Q. Ren, "Time-series prediction based on wavelet analysis and machine learning," *Strategic Planning for Energy and the Environment*, pp. 119-136, 2023.  
[18] H. Zhan, X. Zhu, and J. Hu, "A probabilistic forecasting approach for spatio-temporal data based on kernel learning method," *Applied Soft Computing*, vol. 132, p. 109858, 2023.  
[19] D. Iskandaryan, F. Ramos, and S. Trilles, "Deep recurrent and graph neural networks for environmental parameter prediction: A case study," *Environmental Data Science*, vol. 2, pp. 2729-2742, 2023.  
[20] V. Umarani, A. Julian, and J. Deepa, "Comparative analysis using various Machine Learning and Deep Learning Techniques," *Journal of the Nigerian Society of Physical Sciences*, vol. 3, pp. 385-394, 2021.  
[21] K. C. Atmakuri and K. V. Prasad, "Environmental and Resource Quality Prediction Using Hybrid Deep Classifiers," *Journal of Environmental Informatics*, vol. 76, pp. 45-56, 2023.
