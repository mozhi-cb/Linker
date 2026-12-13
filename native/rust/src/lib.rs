//! Small, dependency-free CPU matrix primitives for Linker.

use std::error::Error;
use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MatrixError {
    InvalidShape,
    ShapeMismatch,
}

impl fmt::Display for MatrixError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MatrixError::InvalidShape => write!(f, "matrix dimensions must be positive and match data"),
            MatrixError::ShapeMismatch => write!(f, "matrix multiplication shape mismatch"),
        }
    }
}

impl Error for MatrixError {}

#[derive(Debug, Clone, PartialEq)]
pub struct Matrix {
    rows: usize,
    cols: usize,
    data: Vec<f32>,
}

impl Matrix {
    pub fn new(rows: usize, cols: usize, data: Vec<f32>) -> Result<Self, MatrixError> {
        if rows == 0 || cols == 0 || rows.checked_mul(cols) != Some(data.len()) {
            return Err(MatrixError::InvalidShape);
        }
        Ok(Self { rows, cols, data })
    }

    pub fn rows(&self) -> usize { self.rows }
    pub fn cols(&self) -> usize { self.cols }
    pub fn data(&self) -> &[f32] { &self.data }

    pub fn matmul(&self, other: &Self) -> Result<Self, MatrixError> {
        if self.cols != other.rows {
            return Err(MatrixError::ShapeMismatch);
        }
        let output_len = self.rows.checked_mul(other.cols).ok_or(MatrixError::InvalidShape)?;
        let mut output = vec![0.0; output_len];
        for row in 0..self.rows {
            for inner in 0..self.cols {
                let left = self.data[row * self.cols + inner];
                for col in 0..other.cols {
                    output[row * other.cols + col] += left * other.data[inner * other.cols + col];
                }
            }
        }
        Self::new(self.rows, other.cols, output)
    }
}

#[cfg(test)]
mod tests {
    use super::{Matrix, MatrixError};

    #[test]
    fn multiplies_row_major_matrices() {
        let a = Matrix::new(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let b = Matrix::new(2, 1, vec![5.0, 6.0]).unwrap();
        assert_eq!(a.matmul(&b).unwrap().data(), &[17.0, 39.0]);
    }

    #[test]
    fn rejects_bad_dimensions() {
        assert_eq!(Matrix::new(2, 2, vec![1.0]).unwrap_err(), MatrixError::InvalidShape);
        let a = Matrix::new(1, 2, vec![1.0, 2.0]).unwrap();
        let b = Matrix::new(3, 1, vec![1.0, 2.0, 3.0]).unwrap();
        assert_eq!(a.matmul(&b).unwrap_err(), MatrixError::ShapeMismatch);
    }
}
