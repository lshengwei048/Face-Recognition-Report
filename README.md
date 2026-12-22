# Face-Recognition-Report

## 成員:林宗翰11224118、羅聖幃11224123、錢俊宇11224127

## 使用 Google Colab 和機器學習實現人臉識別（scikit-learn ANN / MLP）

參考文章：[使用 Google Colab 和機器學習實現人臉識別（Toolify）](https://www.toolify.ai/tw/ai-news-tw/%E4%BD%BF%E7%94%A8-google-colab-%E5%92%8C%E6%A9%9F%E5%99%A8%E5%AD%B8%E7%BF%92%E5%AF%A6%E7%8F%BE%E4%BA%BA%E8%87%89%E8%AD%98%E5%88%A5-3430881)

報告格式參考：[tomb030/Fashion-MNIST-Report](https://github.com/tomb030/Fashion-MNIST-Report)

執行環境：Google Colab（CPU 即可，不需要 GPU）。本 README 的數字為實際執行 `Face_Recognition.ipynb` 的結果；在 Colab 重跑時，因函式庫版本與隨機性，數字可能略有差異。

專案檔案：

- `Face_Recognition.ipynb`：完整 Notebook（含執行輸出，可直接上傳 Colab 執行）
- `images/`：各步驟產生的圖（執行 Notebook 時會自動重新產生）

### Step 1 載入資料

![載入資料](images/step1-data-overview.svg)

實際結果：使用原文提到的 Labeled Faces in the Wild (LFW)，只保留每人至少 70 張照片的人物，共 7 人、1,288 張灰階人臉圖，每張 50×37，攤平後 1,850 個特徵。各人張數：Ariel Sharon 77、Colin Powell 236、Donald Rumsfeld 121、George W Bush 530、Gerhard Schroeder 109、Hugo Chavez 71、Tony Blair 144。

與原文差異：原文建議手動下載 Yale Face Database 並解壓縮到 Google Drive；本專案改用原文同樣提到的 LFW，透過 scikit-learn 自動下載，不需手動上傳，任何人打開 Notebook 都能重現。資料明顯不平衡（George W Bush 佔 41%），這會影響後面的結果判讀。

### Step 2 顯示第一張訓練圖

![各人物樣本](images/step2-sample-faces.svg)

實際結果：第一張訓練圖標籤為 5，代表 Hugo Chavez。圖中為 7 位人物各一張樣本，皆為灰階、已裁切對齊的人臉。

與原文差異：原文範例是單張圖；這裡改成 7 人並排，方便一次看清每個類別長什麼樣。

### Step 3 資料預處理

實際結果：Notebook 保留原文的 OpenCV 預處理函式（讀圖 → 轉灰階 → 統一尺寸 → 從檔名取標籤），自備照片時可直接套用，例如讀取 Google Drive 的資料夾。LFW 本身已是灰階且尺寸一致，主流程不需再跑這段。

與原文差異：原文目標尺寸寫 (77, 68)；本專案函式預設改為 (37, 50)，配合 LFW 縮小後的圖寬×高。像素標準化不在這一步做，而是放到 Step 6 的優化版一起處理。

### Step 4 分割訓練集和測試集

實際結果：訓練集形狀 (1030, 1850)，測試集形狀 (258, 1850)，即 80% / 20% 切分。

與原文差異：原文只寫 `test_size=0.2, random_state=42`；本專案多加 `stratify=y`，讓每個人在訓練集與測試集的比例一致，避免某個人的照片幾乎全被分到同一邊。

### Step 5 訓練模型（照原文參數）

實際結果：隱藏層 200 個神經元、`activation='logistic'`、`solver='adam'`、`batch_size=1`、早停，實際迭代 12 輪，測試準確率 **0.4109**。

與原文差異：原文範例輸出準確率 0.95（3 個人、60 筆測試），那是示意數字，不是這份資料的真實結果。照原文參數在 LFW 上實際跑，0.4109 剛好等於最多數類別 George W Bush 的比例——模型幾乎把所有人都猜成同一人。原因：像素特徵未標準化、logistic 激活容易飽和、`batch_size=1` 梯度更新太吵。原文最後也建議調整激活函數、批次大小等參數，下一步就照這個方向優化。

### Step 6 效能優化後再訓練

![訓練過程](images/step6-training-loss.svg)

實際結果：加上 StandardScaler 標準化、PCA 降維到 150 維、改用 ReLU 激活與 `batch_size=32` 後，實際迭代 29 輪，訓練 loss 隨迭代下降，測試準確率提升到 **0.8295**，訓練時間也從約 36 秒縮短到約 3 秒。

與原文差異：這一步是原文「結果分析與效能優化」建議的實際落地（換激活函數、調批次大小），另外加上原文沒寫的標準化與 PCA 降維；PCA 把 1,850 個像素壓成 150 個主要特徵，概念上就是經典的 eigenfaces。

### Step 7 評估模型

![混淆矩陣](images/step7-confusion-matrix.svg)

![預測範例](images/step7-prediction-examples.svg)

實際結果：10 折交叉驗證（訓練集）平均準確度 **0.8068**，標準差 0.0269。測試集 classification report：整體 accuracy 0.83，macro avg F1 0.76。表現最好的是 George W Bush（F1 0.90，樣本最多）；最差的是 Hugo Chavez（recall 只有 0.36，71 張裡多數被誤認成別人）。

與原文差異：原文的 classification report 是 3 個人的示意輸出；這裡是 7 人、258 筆測試的真實輸出，並多附混淆矩陣圖與答對／答錯範例圖，方便看模型到底把誰認成誰。

### Step 8 模型架構

![模型架構](images/step8-model-architecture.svg)

實際結果：輸入 1,850 個像素 → PCA 150 維 → 隱藏層 200 個神經元（ReLU）→ 輸出 7 人。MLP 權重形狀 (150, 200) 與 (200, 7)，總參數 **31,607**。

與原文差異：原文沒有 PCA，輸入直接進隱藏層，參數會是 371,607；降維後參數少了約 92%，準確率反而更高。

## 結論

- 照原文參數訓練，測試準確率約 0.41，等於全猜最多數類別，模型沒有真正學會分辨人臉。
- 照原文的優化建議調整（標準化 + PCA 150 + ReLU + batch_size=32），測試準確率提升到約 0.83，10 折交叉驗證平均約 0.81。
- 樣本最少的人召回率最低；增加訓練資料、資料增強，或改用 CNN，通常能再往上推。
- 本專案只用公開的 LFW 資料集做教學示範；真實人臉辨識涉及隱私與同意，不能直接拿來辨識未同意的人。
