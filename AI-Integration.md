---

# **AI-Based Drug Recommendation System in .NET**

## **Overview**
This system provides **AI-driven recommendations** for drugs or native medicines based on user-provided symptoms. It utilizes **ML.NET** to train a model that predicts the best medicine for given symptoms.

---

## **1. Prerequisites**
- .NET Core SDK (7.0 or later)  
- ML.NET Libraries  
- A dataset (`training_data.csv`) with symptoms and corresponding medicines  

---

## **2. Installation**
### **Step 1: Install ML.NET Packages**
Run the following command in the terminal:
```sh
dotnet add package Microsoft.ML
dotnet add package Microsoft.ML.MLNetConsole
```

---

## **3. Data Model**
Define the structure of training data:

```csharp
public class SymptomMedicineData
{
    [LoadColumn(0)]
    public string Symptoms { get; set; } // Example: "Headache, Fever"
    
    [LoadColumn(1)]
    public string Medicine { get; set; } // Example: "Paracetamol"
}
```

---

## **4. Training the AI Model**
Create a class to train and save the machine learning model:

```csharp
using Microsoft.ML;
using Microsoft.ML.Data;
using System;
using System.IO;

public class DrugRecommendationML
{
    private static string modelPath = "mlmodel.zip";
    private static MLContext mlContext = new MLContext();
    private static ITransformer trainedModel;

    public static void TrainModel()
    {
        var dataPath = "training_data.csv"; // Ensure this CSV file exists
        IDataView dataView = mlContext.Data.LoadFromTextFile<SymptomMedicineData>(dataPath, separatorChar: ',', hasHeader: true);

        var pipeline = mlContext.Transforms.Text.FeaturizeText("SymptomsFeaturized", "Symptoms")
            .Append(mlContext.Transforms.Conversion.MapValueToKey("MedicineKey", "Medicine"))
            .Append(mlContext.Transforms.Concatenate("Features", "SymptomsFeaturized"))
            .Append(mlContext.MulticlassClassification.Trainers.SdcaMaximumEntropy("MedicineKey", "Features"))
            .Append(mlContext.Transforms.Conversion.MapKeyToValue("PredictedMedicine", "MedicineKey"));

        trainedModel = pipeline.Fit(dataView);

        mlContext.Model.Save(trainedModel, dataView.Schema, modelPath);
        Console.WriteLine("Model trained and saved.");
    }

    public static string PredictMedicine(string symptoms)
    {
        if (!File.Exists(modelPath))
            TrainModel();

        var predictionEngine = mlContext.Model.CreatePredictionEngine<SymptomMedicineData, MedicinePrediction>(trainedModel);
        var prediction = predictionEngine.Predict(new SymptomMedicineData { Symptoms = symptoms });

        return prediction.Medicine;
    }
}

public class MedicinePrediction
{
    [ColumnName("PredictedMedicine")]
    public string Medicine { get; set; }
}
```

---

## **5. Training Data**
Create a CSV file (`training_data.csv`) with sample training data:

```
Symptoms,Medicine
Headache,Paracetamol
Cough,Herbal Tea
Fever,Ibuprofen
Cold,Ginger Honey
Sore Throat,Lozenges
```

---

## **6. API Integration**
Create an ASP.NET Core Web API controller that interacts with the AI model.

```csharp
[ApiController]
[Route("api/ai-recommendation")]
public class AIRecommendationController : ControllerBase
{
    [HttpPost]
    public IActionResult GetAIMedicine([FromBody] List<string> symptoms)
    {
        string symptomInput = string.Join(", ", symptoms);
        string recommendedMedicine = DrugRecommendationML.PredictMedicine(symptomInput);

        return Ok(new { symptoms, recommendedMedicine });
    }
}
```

---

## **7. Testing the API**
### **Using Postman or Swagger**
- **Endpoint:** `POST /api/ai-recommendation`
- **Request Body:**
  ```json
  ["Headache", "Fever"]
  ```
- **Expected Response:**
  ```json
  {
    "symptoms": ["Headache", "Fever"],
    "recommendedMedicine": "Paracetamol"
  }
  ```

---

## **8. Next Steps**
✅ **Hybrid Approach:** Combine rule-based and AI-based recommendations  
✅ **User Feedback System:** Allow users to rate recommendations for improved accuracy  
✅ **Cloud Deployment:** Deploy model to Azure for scalability  

---

## **9. Contributing**
- **Fork this repository**
- **Create a new branch** (`feature-branch-name`)
- **Commit changes** (`git commit -m "Your message"`)
- **Push the branch** (`git push origin feature-branch-name`)
- **Create a Pull Request**

---

## **10. License**
This project is licensed under the **MIT License**. See [[LICENSE](https://chatgpt.com/c/LICENSE)](LICENSE) for details. 🚀