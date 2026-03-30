use polars::prelude::*;
use linfa::prelude::*;
use linfa_linear::LinearRegression;
use ndarray::{Array1, Array2};

fn main() -> Result<(), Box<dyn std::error::Error>> {

    //  Cargar datos
    let df = CsvReader::from_path("data/01_micro_experimento_limpio.csv")?
        .infer_schema(None)
        .has_header(true)
        .finish()?;

    println!("Datos:\n{:?}", df.head(Some(5)));

    //  Convertir a f64
    let x1_series = df.column("Nitrogeno_kg_ha")?.cast(&DataType::Float64)?;
    let x1 = x1_series.f64()?;

    let x2_series = df.column("Potasio_kg_ha")?.cast(&DataType::Float64)?;
    let x2 = x2_series.f64()?;

    let y = df.column("Rendimiento_ton_ha")?.f64()?;

    let n = x1.len();

    //  Matriz X
    let mut x = Array2::<f64>::zeros((n, 2));

    for i in 0..n {
        x[[i, 0]] = x1.get(i).unwrap();
        x[[i, 1]] = x2.get(i).unwrap();
    }

    //  Vector Y
    let y_array = Array1::from_iter(y.into_no_null_iter());

    let dataset = Dataset::new(x, y_array);

    //  Modelo
    let model = LinearRegression::new();
    let fitted = model.fit(&dataset)?;

    let b0 = fitted.intercept();
    let b1 = fitted.params()[0];
    let b2 = fitted.params()[1];

    println!("\n--- MODELO ---");
    println!("y^ = {:.2} + {:.3}·x1 + {:.3}·x2", b0, b1, b2);

    //  Predicciones
    let y_pred = fitted.predict(&dataset);

    //  MÉTRICAS

    // MAE
    let mae = y_pred.iter()
        .zip(dataset.targets())
        .map(|(p, y)| (p - y).abs())
        .sum::<f64>() / n as f64;

    // RMSE
    let rmse = (y_pred.iter()
        .zip(dataset.targets())
        .map(|(p, y)| (p - y).powi(2))
        .sum::<f64>() / n as f64).sqrt();

    // R2
    let mean_y = dataset.targets().mean().unwrap();

    let ss_tot = dataset.targets().iter()
        .map(|y| (y - mean_y).powi(2))
        .sum::<f64>();

    let ss_res = y_pred.iter()
        .zip(dataset.targets())
        .map(|(p, y)| (y - p).powi(2))
        .sum::<f64>();

    let r2 = 1.0 - (ss_res / ss_tot);

    println!("\n--- MÉTRICAS ---");
    println!("MAE: {:.4}", mae);
    println!("RMSE: {:.4}", rmse);
    println!("R2: {:.4}", r2);

    //  INTERPRETACIÓN AUTOMÁTICA

    println!("\n--- ANÁLISIS ---");

    println!(
        "• El MAE de {:.2} nos indica que, en el día a día, nuestras predicciones de rendimiento se desvían de la realidad en aproximadamente {:.2} toneladas por hectárea.",
        mae, mae
    );

    println!(
        "• El RMSE de {:.2} es cercano al MAE, lo cual indica que no existen errores grandes o atípicos que estén afectando significativamente el modelo.",
        rmse
    );

    println!(
        "• Finalmente, un R2 de {:.4} significa que el {:.2}% de la variabilidad del rendimiento está siendo explicado por el nitrógeno y el potasio aplicados.",
        r2, r2 * 100.0
    );

    println!(
        "• El {:.2}% restante se debe a factores no incluidos en el modelo, como condiciones climáticas, calidad del suelo o presencia de plagas.",
        (1.0 - r2) * 100.0
    );

    Ok(())
}
