export type BdlMethod =
  | "Deterministic MLP"
  | "MC Dropout"
  | "Bayes by Backprop"
  | "Laplace Approx."
  | "Deep Ensembles";

export interface DataPoint1D {
  x: number;
  y: number;
}

export interface DataPoint2D {
  x1: number;
  x2: number;
  label: 0 | 1;
}

export interface BdlHyperparams {
  method: BdlMethod;
  hiddenUnits: number;
  epochs: number;
  learningRate: number;
  mcSamples: number;
  dropoutRate: number;
  klWeight: number;
  priorSigma: number;
  ensembleSize: number;
}

export interface RegressionCurvePoint {
  x: number;
  yTrue: number;
  mean: number;
  aleatoricStd: number;
  epistemicStd: number;
  totalStd: number;
  upper95: number;
  lower95: number;
  upperAleatoric: number;
  lowerAleatoric: number;
}

export interface RegressionRunResult {
  method: BdlMethod;
  curve: RegressionCurvePoint[];
  samplePaths: number[][];
  lossHistory: { epoch: number; loss: number }[];
  metrics: {
    rmseId: number;
    nllId: number;
    picp95: number;
    epistemicId: number;
    epistemicGap: number;
    epistemicOod: number;
    epistemicRatioOodId: number;
    trainTimeMs: number;
  };
}

export interface ExperimentRecord {
  id: string;
  name: string;
  method: BdlMethod;
  scenario: string;
  author: string;
  hyperparams: Partial<BdlHyperparams>;
  metrics: Record<string, number>;
  notes?: string;
  createdAt: string;
}

export interface DatasetRecord {
  id: string;
  title: string;
  taskType: "regression_1d" | "classification_2d";
  description: string;
  points1D?: DataPoint1D[];
  points2D?: DataPoint2D[];
  noiseLevel: number;
  createdAt: string;
}

export interface PredictionLogRecord {
  id: string;
  experimentName: string;
  method: BdlMethod;
  inputX: number;
  meanPred: number;
  aleatoricStd: number;
  epistemicStd: number;
  totalStd: number;
  isOodFlag: boolean;
  createdAt: string;
}
