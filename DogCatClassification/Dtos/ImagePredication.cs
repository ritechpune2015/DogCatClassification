using Microsoft.ML.Data;
using System;
using System.Collections.Generic;
using System.Text;

namespace DogCatClassification.Dtos
{
    public class ImagePrediction
    {
        [ColumnName("PredictedLabel")]
        public string PredictedLabel { get; set; }

        public float[] Score { get; set; }
    }
}
