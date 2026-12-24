package spl.synapse;

public enum Activation {
    RELU("relu"),
    SIGMOID("sigmoid"),
    SOFTMAX("softmax");

    private final String jsonName;

    Activation(String jsonName) {
        this.jsonName = jsonName;
    }

    public String jsonName() {
        return jsonName;
    }

    public static Activation fromName(String s) {
        for (Activation a : values()) {
            if (a.jsonName.equals(s)) {
                return a;
            }
        }
        return null;
    }

    public boolean isElementwise() {
        return this != SOFTMAX;
    }

    public double apply(double z) {
        if (this == SOFTMAX) {
            throw new UnsupportedOperationException("softmax is applied to a row");
        } else if (this == RELU) {
            return Math.max(0.0, z);
        } else if (this == SIGMOID) {
            double expNegZ = StrictMath.exp(-z);
            return 1.0 / (1.0 + expNegZ);
        } else {
            throw new IllegalStateException("Unknown activation: " + this);
        }   
     }

    public double derivative(double z, double a) {
if (this == SOFTMAX) {
            throw new UnsupportedOperationException("softmax derivative is not used");
        } else if (this == RELU) {
            if (z > 0.0) {
                return 1.0;
            } else {
                return 0.0;
            }
        } else if (this == SIGMOID) {
            return a * (1.0 - a);
        } else {
            throw new IllegalStateException("Unknown activation: " + this);
        } 
       }

    public static void softmaxRow(double[] z, double[] out) {
if (z == null || out == null) {
            throw new IllegalArgumentException("Input and output arrays must not be null");
        }
        if (z.length != out.length) {
            throw new IllegalArgumentException("Input and output arrays must have the same length");
        }
        if (z.length == 0) {
            throw new IllegalArgumentException("Input array must not be empty");
        }

        double max = z[0];
        for (int j = 1; j < z.length; j++) {
            if (z[j] > max) {
                max = z[j];
            }
        }

        double sum = 0.0;
        for (int j = 0; j < z.length; j++) {
            double e = StrictMath.exp(z[j] - max);
            out[j] = e;
            sum = sum + e;
        }

        for (int j = 0; j < z.length; j++) {
            out[j] = out[j] / sum;
        }  
      }
}
