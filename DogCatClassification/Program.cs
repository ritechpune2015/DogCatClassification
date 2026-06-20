using DogCatClassification.Dtos;
using Microsoft.ML;
using Microsoft.ML.Vision;

MLContext mlContext =new MLContext(seed: 1);

string imagesFolder =@"D:\Images";

var images =
    LoadImages(imagesFolder);

IDataView imageData =
    mlContext.Data.LoadFromEnumerable(images);

Console.WriteLine("Schema:");

foreach (var column in imageData.Schema)
{
    Console.WriteLine(column.Name);
}

var split =
    mlContext.Data.TrainTestSplit(
        imageData,
        testFraction: 0.2);

var preprocessingPipeline =
    mlContext.Transforms
    .Conversion.MapValueToKey(
        outputColumnName: "LabelAsKey",
        inputColumnName: "Label")

    .Append(
        mlContext.Transforms
        .LoadRawImageBytes(
            outputColumnName: "Image",
            imageFolder: "",
            inputColumnName: nameof(ImageData.ImagePath)));

var options =
new ImageClassificationTrainer.Options()
{
    FeatureColumnName = "Image",
    LabelColumnName = "LabelAsKey",

    Arch =
    ImageClassificationTrainer
    .Architecture
    .ResnetV250,

    Epoch = 5,

    BatchSize = 10,

    LearningRate = 0.01f

    // ValidationSet removed
};

var trainingPipeline =
    preprocessingPipeline
    .Append(
    mlContext.MulticlassClassification
    .Trainers
    .ImageClassification(options))

    .Append(
    mlContext.Transforms
    .Conversion
    .MapKeyToValue(
        "PredictedLabel"));

Console.WriteLine(
    "Training Started...");

var model =
    trainingPipeline
    .Fit(split.TrainSet);

Console.WriteLine(
    "Training Completed");

var predictions =
    model.Transform(split.TestSet);

var metrics =
    mlContext.MulticlassClassification
    .Evaluate(
        predictions,
        labelColumnName: "LabelAsKey");

Console.WriteLine(
    $"Micro Accuracy : {metrics.MicroAccuracy}");

Console.WriteLine(
    $"Macro Accuracy : {metrics.MacroAccuracy}");

mlContext.Model.Save(
    model,
    split.TrainSet.Schema,
    "AnimalClassifier.zip");

Console.WriteLine("Model Saved");



static IEnumerable<ImageData>
        LoadImages(
            string folder)
{
    var files =
    Directory
    .GetFiles(folder,
    "*.*",
    SearchOption.AllDirectories)
    .Where(f =>
    f.EndsWith(".jpg") ||
    f.EndsWith(".jpeg") ||
    f.EndsWith(".png") ||
    f.EndsWith(".BMP"));

    foreach (var file in files)
    {
        yield return
        new ImageData
        {
            ImagePath = file,
            Label =
            Directory
            .GetParent(file)
            .Name
        };
    }
}
