// **************************************************
// Copyright (c) 2026, Mayank Mishra
// **************************************************

use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadwriteArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

#[pyfunction]
fn build_blending_indices(
    mut dataset_index: PyReadwriteArray1<i16>,
    mut dataset_sample_index: PyReadwriteArray1<i64>,
    weights: Vec<f64>,
    num_datasets: usize,
    size: usize,
) -> PyResult<()> {
    if num_datasets == 0 || num_datasets > weights.len() {
        return Err(PyValueError::new_err("every dataset needs a weight"));
    }

    let dataset_index = dataset_index.as_slice_mut()?;
    let dataset_sample_index = dataset_sample_index.as_slice_mut()?;

    if dataset_index.len() < size || dataset_sample_index.len() < size {
        return Err(PyValueError::new_err("the indices are shorter than size"));
    }

    let weights = &weights[..num_datasets];

    // the number of samples taken from every dataset
    let mut current_samples = vec![0i64; num_datasets];

    for sample_idx in 0..size {
        // the dataset with the largest sampling error so far, the first one on ties
        let sample_idx_double = (sample_idx as f64).max(1.0);
        let mut max_error_index = 0;
        let mut max_error = weights[0] * sample_idx_double - current_samples[0] as f64;

        for dataset_idx in 1..num_datasets {
            let error = weights[dataset_idx] * sample_idx_double - current_samples[dataset_idx] as f64;
            if error > max_error {
                max_error = error;
                max_error_index = dataset_idx;
            }
        }

        dataset_index[sample_idx] = max_error_index as i16;
        dataset_sample_index[sample_idx] = current_samples[max_error_index];
        current_samples[max_error_index] += 1;
    }

    Ok(())
}

#[pyfunction]
fn build_sample_idx<'py>(
    py: Python<'py>,
    sizes: PyReadonlyArray1<i32>,
    doc_idx: PyReadonlyArray1<i64>,
    seq_length: i64,
    num_epochs: i64,
    tokens_per_epoch: i64,
) -> PyResult<Bound<'py, PyArray2<i64>>> {
    if seq_length <= 1 {
        return Err(PyValueError::new_err("seq_length has to be > 1"));
    }

    if num_epochs <= 0 {
        return Err(PyValueError::new_err("num_epochs has to be > 0"));
    }

    if tokens_per_epoch <= 1 {
        return Err(PyValueError::new_err("tokens_per_epoch has to be > 1"));
    }

    let sizes = sizes.as_slice()?;
    let doc_idx = doc_idx.as_slice()?;
    let num_samples = ((num_epochs * tokens_per_epoch - 1) / seq_length) as usize;
    let mut sample_idx = Vec::with_capacity(2 * (num_samples + 1));

    let mut doc_idx_index: usize = 0;
    let mut doc_offset: i64 = 0;
    sample_idx.extend([0, 0]);

    for _ in 0..num_samples {
        let mut remaining_seq_length = seq_length + 1;
        while remaining_seq_length != 0 {
            let doc_length = doc_idx
                .get(doc_idx_index)
                .and_then(|&doc_id| usize::try_from(doc_id).ok())
                .and_then(|doc_id| sizes.get(doc_id))
                .map(|&size| i64::from(size) - doc_offset)
                .ok_or_else(|| PyValueError::new_err("a document of doc_idx isn't in sizes or doc_idx ends early"))?;

            remaining_seq_length -= doc_length;

            if remaining_seq_length <= 0 {
                // the sample ends in this document, the next one starts at its last token (the -1)
                doc_offset += remaining_seq_length + doc_length - 1;
                remaining_seq_length = 0;
            } else {
                // the sample goes on in the next document
                doc_idx_index += 1;
                doc_offset = 0;
            }
        }

        sample_idx.extend([doc_idx_index as i64, doc_offset]);
    }

    PyArray1::from_vec(py, sample_idx).reshape([num_samples + 1, 2])
}

#[pymodule]
#[pyo3(name = "_C")]
fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(build_blending_indices, module)?)?;
    module.add_function(wrap_pyfunction!(build_sample_idx, module)?)?;
    Ok(())
}
