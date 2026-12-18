import cv2
import numpy as np
import sys
import os

#image preprocessing parameters
GAUSSIAN_KERNEL = (5, 5)
GAUSSIAN_SIGMA = 1.5
CANNY_LOW = 75
CANNY_HIGH = 200

#hough Circle Transform parameters
MIN_RADIUS = 25
MAX_RADIUS = 85
RADIUS_STEP = 2
ANGLE_STEP = 5

MIN_DISTANCE = 50
VOTE_THRESHOLD = 25

#classification parameters
COIN_MASK_SCALE = 0.8
MIN_COLOR_GAP = 10
ALL_PENNY_REDNESS = 30

#physical diameters of US coins in mm
COIN_DIAMETERS = {
    "Penny": 19.05,
    "Nickel": 21.21,
    "Dime": 17.91,
    "Quarter": 24.26
}

#coin values in cents
COIN_VALUES = {
    "Penny": 1,
    "Nickel": 5,
    "Dime": 10,
    "Quarter": 25
}

#display image function to reduce redundant code
def display_image(title, image):
    if os.environ.get("HEADLESS") == "1":
        return

    cv2.imshow(title, image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

#validate arguments
if len(sys.argv) != 2:
    sys.exit("Usage: python3 coin_detection.py <image_path>")

#load image
image = cv2.imread(sys.argv[1])

if image is None:
    sys.exit("Error: Could not load image.")

#resize the image while preserving aspect ratio
target_width = 716

height, width = image.shape[:2]

scale = target_width / width

new_height = int(height * scale)

image = cv2.resize(image, (target_width, new_height))

#convert image to grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

#apply Gaussian smoothing
blurred = cv2.GaussianBlur(gray, GAUSSIAN_KERNEL, GAUSSIAN_SIGMA)

#apply Canny edge detection
edges = cv2.Canny(blurred, CANNY_LOW, CANNY_HIGH)

#display images
display_image("Original Image", image)
display_image("Grayscale Image", gray)
display_image("Blurred Image", blurred)
display_image("Canny Edges", edges)

#get the dimensions of the image
rows, cols = edges.shape

#get coordinates of edge pixels
edge_y, edge_x = np.where(edges > 0)

#create possible radii
radii = np.arange(MIN_RADIUS, MAX_RADIUS + 1, RADIUS_STEP)

#create an accumulator for possible circle centers and radii
accumulator = np.zeros((len(radii), rows, cols), dtype=np.uint16)

#consider angles from 0 to 360 degrees
angles = np.deg2rad(np.arange(0, 360, ANGLE_STEP))

#each edge pixel votes for possible circle centers at different radii
for r_index, radius in enumerate(radii):

    #check at each angle
    for theta in angles:

        #calculate possible centers for all edge pixels using equations below
        # a = x - rcos(theta)
        # b = y - rsin(theta)
        a = np.rint(edge_x - radius * np.cos(theta)).astype(int)
        b = np.rint(edge_y - radius * np.sin(theta)).astype(int)

        #only keep centers within the image
        valid = (a >= 0) & (a < cols) & (b >= 0) & (b < rows)

        #add votes to the accumulator
        np.add.at(accumulator[r_index], (b[valid], a[valid]), 1)

#find the maximum votes for each possible center across all radii
accumulator_2d = np.max(accumulator, axis=0)

#normalize accumulator to 0-255 to display
accumulator_image = cv2.normalize(accumulator_2d, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

display_image("Hough Accumulator", accumulator_image)

#copy accumulator to avoid modifying original votes
suppressed = accumulator.copy()

#store detected circles
detected_circles = []

while True:
    #finds circle with highest remaining votes
    r_index, b, a = np.unravel_index(np.argmax(suppressed), suppressed.shape)

    votes = int(suppressed[r_index, b, a])

    #stop NMS if remaining circles do not have enough votes
    if votes < VOTE_THRESHOLD:
        break

    #get detected radius
    radius = int(radii[r_index])

    #save the detected circle
    detected_circles.append((int(a), int(b), radius, votes))

    #suppress nearby circle candidates
    for y in range(max(0, b - MIN_DISTANCE), min(rows, b + MIN_DISTANCE + 1)):
        for x in range(max(0, a - MIN_DISTANCE), min(cols, a + MIN_DISTANCE + 1)):

            #calculate squared Euclidean distance
            distance_squared = (x - a)**2 + (y - b)**2

            #check if the candidate center is within the suppression distance
            if distance_squared <= MIN_DISTANCE**2:

                #remove candidates at this center for all radii sizes
                suppressed[:, y, x] = 0

#draw detected circles
result = image.copy()

for a, b, radius, votes in detected_circles:
    cv2.circle(result, (a, b), radius, (0, 255, 0), 2)
    cv2.circle(result, (a, b), 3, (0, 0, 255), -1)

#display results of Hough transform and NMS
display_image("Detected Coins", result)

#store color information for each detected coin
coin_data = []
red_differences = []

#draw circles inside the detected coins to avoid background pixels when looking at color info
for a, b, radius, votes in detected_circles:
    mask = np.zeros((rows, cols), dtype=np.uint8)
    cv2.circle(mask, (a, b), int(radius * COIN_MASK_SCALE), 255, -1)

    #average color of inside the mask
    mean_bgr = cv2.mean(image, mask=mask)
    blue, green, red = mean_bgr[:3]

    #calculate redness relative to blue
    red_difference = red - blue
    red_differences.append(red_difference)
    coin_data.append((a, b, radius, red_difference))

#sort red differences from smallest to largest
sorted_differences = sorted(red_differences)

#find the largest gap between neighboring values to disinguish pennies
largest_gap = 0
threshold = None

for i in range(len(sorted_differences) - 1):
    gap = sorted_differences[i + 1] - sorted_differences[i]

    if gap > largest_gap:
        largest_gap = gap
        threshold = (sorted_differences[i] + sorted_differences[i + 1]) / 2

#classify pennies using relative color differences
penny_radii = []
updated_coin_data = []

#check if all detected coins have strong copper coloring
all_pennies = (len(red_differences) > 0 and all(value > ALL_PENNY_REDNESS for value in red_differences))

for a, b, radius, red_difference in coin_data:
    if all_pennies:
        is_penny = True
    else:
        is_penny = (largest_gap >= MIN_COLOR_GAP and threshold is not None and red_difference > threshold)
        
    if is_penny:
        penny_radii.append(radius)

    updated_coin_data.append((a, b, radius, is_penny))

coin_data = updated_coin_data

#use median penny radius as reference
if len(penny_radii) == 0:
    sys.exit("No reference penny detected for size calibration.")

reference_radius = float(np.median(penny_radii))

#calculate expected size ratios relative to a penny
coin_ratios = {}

for coin, diameter in COIN_DIAMETERS.items():
    coin_ratios[coin] = diameter / COIN_DIAMETERS["Penny"]

coin_counts = {
    "Penny": 0,
    "Nickel": 0,
    "Dime": 0,
    "Quarter": 0
}

#classify coins
classified_coins = []
total_cents = 0

for a, b, radius, is_penny in coin_data:
    if is_penny:
        denomination = "Penny"
    else:
        ratio = radius / reference_radius

        #find denomination with closest expected size ratio
        min_difference = float("inf")
        denomination = None

        for coin in ("Nickel", "Dime", "Quarter"):
            difference = abs(ratio - coin_ratios[coin])

            if difference < min_difference:
                min_difference = difference
                denomination = coin

    coin_counts[denomination] += 1
    classified_coins.append((a, b, radius, denomination))
    total_cents += COIN_VALUES[denomination]

#draw classifications on the original image
classified_result = result.copy()

for a, b, radius, denomination in classified_coins:
    cv2.putText(classified_result, denomination, (a - radius, b - radius - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

#display total monetary value
cv2.putText(classified_result, "Total: ${:.2f}".format(total_cents / 100), (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

#save final classified image
output_dir = "images/results"
os.makedirs(output_dir, exist_ok=True)

input_name = os.path.splitext(os.path.basename(sys.argv[1]))[0]
output_path = os.path.join(output_dir, f"{input_name}_output.png")

cv2.imwrite(output_path, classified_result)
print(f"Saved output to: {output_path}")

#display final classified image
display_image("Classified Coins", classified_result)

#print results summary
print("\n------------Coin Detection Results------------\n")

print("Total coins detected:", len(detected_circles))
print()

for coin, count in coin_counts.items():
    if coin == "Penny":
        print(f"Pennies: {count}")
    else:
        print(f"{coin}s: {count}")

print("\nTotal value: ${:.2f}\n".format(total_cents / 100))
print("-----------------------------------------------\n")