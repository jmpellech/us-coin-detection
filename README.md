# Automatic U.S. Coin Detection and Classification

A computer vision application developed in Python that automatically detects, classifies, and counts U.S. coins in images, then calculates their total monetary value.

This project was developed for CS555: Digital Image Processing at Binghamton University. It uses traditional image processing techniques rather than machine learning, with custom implementations of the Hough Circle Transform and non-maximum suppression.

## Technologies Used

- **Python** — Main programming language
- **OpenCV** — Image processing and visualization
- **NumPy** — Numerical operations and accumulator management

## Methodology

The program processes images through several stages:

1. **Image Preprocessing:** Converts images to grayscale, applies Gaussian smoothing, and uses Canny edge detection to identify coin boundaries.
2. **Hough Circle Transform:** Uses a custom 3D voting accumulator to locate potential circular coin boundaries across different radii.
3. **Non-Maximum Suppression:** Eliminates duplicate detections by suppressing nearby circle candidates.
4. **Coin Classification:** Distinguishes pennies using color characteristics and classifies remaining coins using their relative sizes, calibrated against a detected penny.
5. **Value Calculation:** Counts each denomination and calculates the total monetary value.

## Example Outputs

### Mixed Coin Detection

![Mixed Coin Detection](images/results/success_case_1_output.png)

### Closely Arranged Coins

![30 Coin Detection](images/results/success_case_3_output.png)

### Large Number of Coins

![100 Penny Detection](images/results/success_case_5_output.png)

### Example of a Classification Error

![Classification Error](images/results/fail_case_1_output.png)

## Experimental Results

The algorithm was evaluated using 14 test images containing a total of 305 U.S. coins, including different backgrounds, lighting conditions, and coin arrangements.

| Metric | Result |
| --- | --- |
| Total test images | 14 |
| Total coins | 305 |
| Correctly detected coins | 303 |
| Detection recall | 99.34% |
| Correctly classified detected coins | 297 |
| Classification accuracy | 98.02% |
| Completely successful test images | 9 of 14 |

These results reflect performance on the project's test images.

## Installation

Clone the repository:

```bash
git clone https://github.com/jmpellech/us-coin-detection.git
cd us-coin-detection
```

Install the required dependencies:

```bash
python3 -m pip install -r requirements.txt
```

## Usage

Run the program with the path to an input image:

```bash
python3 coin_detection.py <image_path>
```

For example, to run a successful test case:

```bash
python3 coin_detection.py images/success_case_1.jpeg
```

To run a test case containing detection or classification errors:

```bash
python3 coin_detection.py images/fail_case_1.jpeg
```

**Note:** The program displays intermediate image processing stages. With the image window selected, press any key to advance to the next stage.

## Limitations

- Requires a detected penny to calibrate the sizes of other coin denominations.
- Certain overlapping or closely positioned coins may be missed.
- Discolored pennies and coins with similar visual characteristics may be incorrectly classified.
- Detection performance depends on image quality, lighting, and coin size.

## Documentation

For additional technical details, including implementation decisions, mathematical explanations, and experimental analysis, see the [Final Project Report](docs/CS555%20Final%20Report.pdf).
