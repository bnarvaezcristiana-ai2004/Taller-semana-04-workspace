use polars::prelude::*;
use linfa::prelude::*;
use linfa_linear::LinearRegression;
use ndarray::{Array1, Array2};

fn main() -> Result<(), Box<dyn std::error::Error>> {

    //  Cargar datos sucios
    let df = CsvReader::from_path("data/02_hacienda_historico_sucio.csv")?
        .infer_schema(None)
        .has_header(true)
        .finish()?;

    println!("Datos originales:\n{:?}", df.head(Some(5)));

    //  Convertir columnas a f64
    let n_series = df.column("Nitrogeno_kg_ha")?.cast(&DataType::Float64)?;
    let r_series = df.column("Riego_mm")?.cast(&DataType::Float64)?;
    let rs_series = df.column("Radiacion_Solar_horas")?.cast(&DataType::Float64)?;
    let y_series = df.column("Rendimiento_ton_ha")?.cast(&DataType::Float64)?;

    let n = n_series.f64()?;
    let r = r_series.f64()?;
    let rs = rs_series.f64()?;
    let y = y_series.f64()?;

    let size = n.len();

    //  IMPUTACIÓN (media)
    let mean_n = n.mean().unwrap();
    let mean_r = r.mean().unwrap();
    let mean_rs = rs.mean().unwrap();

    //  Crear matriz X imputada
    let mut x = Array2::<f64>::zeros((size, 3));

    for i in 0..size {
        x[[i, 0]] = n.get(i).unwrap_or(mean_n);
        x[[i, 1]] = r.get(i).unwrap_or(mean_r);
        x[[i, 2]] = rs.get(i).unwrap_or(mean_rs);
    }

    //  Vector Y
    let y_array = Array1::from_iter(y.into_no_null_iter());

    //  ESTANDARIZACIÓN (z-score)
    for j in 0..3 {
        let col = x.column(j);
        let mean = col.mean().unwrap();
        let std = col.std(0.0);

        for i in 0..size {
            x[[i, j]] = (x[[i, j]] - mean) / std;
        }
    }

    let dataset = Dataset::new(x, y_array);

    //  Modelo
    let model = LinearRegression::new();
    let fitted = model.fit(&dataset)?;

    let b0 = fitted.intercept();
    let b = fitted.params();

    println!("\n--- MODELO ---");
    println!(
        "y^ = {:.2} + {:.3}·N + {:.3}·R + {:.3}·RS",
        b0, b[0], b[1], b[2]
    );

    //  Predicciones
    let y_pred = fitted.predict(&dataset);

    let n = size as f64;

    //  MÉTRICAS
    let mae = y_pred.iter()
        .zip(dataset.targets())
        .map(|(p, y)| (p - y).abs())
        .sum::<f64>() / n;

    let rmse = (y_pred.iter()
        .zip(dataset.targets())
        .map(|(p, y)| (p - y).powi(2))
        .sum::<f64>() / n).sqrt();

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

    //  INTERPRETACIÓN
    println!("\n--- ANÁLISIS ---");

    println!(
        "• El MAE de {:.2} indica que el modelo se equivoca en promedio {:.2} ton/ha.",
        mae, mae
    );

    println!(
        "• El RMSE de {:.2} permite detectar errores grandes; al ser cercano al MAE, no hay outliers severos.",
        rmse
    );

    println!(
        "• El R2 de {:.4} indica que el modelo explica el {:.2}% de la variabilidad del rendimiento.",
        r2, r2 * 100.0
    );

    println!(
        "• El {:.2}% restante se debe a factores no incluidos como clima, suelo o plagas.",
        (1.0 - r2) * 100.0
    );

    Ok(())
}
