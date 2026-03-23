import numpy as np
import cv2
import random
import HarrisCorner

#import images
image1 = cv2.imread('nachtwacht1.jpg')
image2 = cv2.imread('nachtwacht2.jpg')

image1_original = image1.copy()
image2_original = image2.copy()

h, w, c = image1.shape
hasResized = False
h2, w2, _ = image2.shape

w_ratio = w/w2 
h_ratio = h/h2

#shrink image if it is too large to display
if(w * h >= 1000000):
    w_sm = int(w / 4)
    h_sm = int(h / 4)
    hasResized = True
else:
    w_sm = w
    h_sm = h
resized_1 = cv2.resize(image1, (w_sm, h_sm), interpolation=cv2.INTER_AREA)
resized_2 = cv2.resize(image2, (w_sm, h_sm), interpolation=cv2.INTER_AREA)

gray1 = cv2.cvtColor(image1, cv2.COLOR_BGR2GRAY)
gray1 = np.float32(gray1)

gray2 = cv2.cvtColor(image2, cv2.COLOR_BGR2GRAY)
gray2 = np.float32(gray2)


def extractPatch(corners, image, patch_size):
    """
    Return a list of patches from the image that is NxN in size,
    each patch uses a corner as center.
    Corners are in (y, x) format.
    """
    patches = []
    for y, x in corners:
        patch = cv2.getRectSubPix(image, (patch_size, patch_size), (int(x), int(y)), None)
        patches.append(patch)
    return patches


def matchPatch(patch1, patch2):
    """
    Perform matching with normalized cross-correlation between each patch
    from image1 and image2. Use bidirectional matching for robustness.
    """
    # Forward match: for every patch from image1, find best match in image2
    forwardMatch = {}
    for i in range(len(patch1)):
        best_match = -1
        best_index = None
        for j in range(len(patch2)):
            result = cv2.matchTemplate(patch2[j], patch1[i], cv2.TM_CCORR_NORMED)
            if result[0][0] > best_match:
                best_match = result[0][0]
                best_index = j
        forwardMatch[i] = (best_index, best_match)

    # Backward match: for every patch from image2, find best match in image1
    backwardMatch = {}
    for j in range(len(patch2)):
        best_match = -1
        best_index = None
        for i in range(len(patch1)):
            result = cv2.matchTemplate(patch1[i], patch2[j], cv2.TM_CCORR_NORMED)
            if result[0][0] > best_match:
                best_match = result[0][0]
                best_index = i
        backwardMatch[j] = (best_index, best_match)

    # Bidirectional consistency check
    matchResult = []
    for patch1_indx, patch2_val in forwardMatch.items():
        patch2_indx = patch2_val[0]
        best_match_bw = backwardMatch[patch2_indx]
        if best_match_bw[0] == patch1_indx:
            #matchResult.append((patch1_indx, patch2_indx))
            if patch2_val[1] > 0.9:  # adjust threshold as needed
                matchResult.append((patch1_indx, patch2_indx))

    return matchResult


def getHomographyMatrix(pts_img1, pts_img2):
    """
    Compute homography matrix using DLT.
    Points are in (y, x) format. H operates on [y, x, 1] vectors.
    """
    pointsMatrix = np.empty((0, 9))
    for i in range(len(pts_img1)):
        x, y = pts_img1[i]   # x=row(y_coord), y=col(x_coord) per original convention
        x_0, y_0 = pts_img2[i]

        temp_mat = np.array([
            [x, y, 1, 0, 0, 0, -x * x_0, -y * x_0, -x_0],
            [0, 0, 0, x, y, 1, -x * y_0, -y * y_0, -y_0]
        ])
        pointsMatrix = np.vstack((pointsMatrix, temp_mat))

    mat = pointsMatrix.T @ pointsMatrix
    eigenval, eigenvector = np.linalg.eigh(mat)

    min_idx = np.argmin(eigenval)
    h = eigenvector[:, min_idx]

    h_mat = h.reshape((3, 3))
    h_mat = h_mat / h_mat[2][2]
    return h_mat

def ransac_affine(pts1, pts2, threshold=5.0, max_iters=5000):
    """
    Use RANSAC to robustly filter inliers.
    Points are in (y, x) format throughout.
    """
    """
    Manual RANSAC using our own homography estimation.
    All points in (y, x) convention.
    """
       # Use affine RANSAC for inlier selection (this works reliably)
    m, inliners = cv2.estimateAffine2D(
        np.array(pts1), np.array(pts2),
        method=cv2.RANSAC, ransacReprojThreshold=5.0, maxIters=10000
    )

    pts1_inliers = [pts1[i] for i in range(len(inliners)) if inliners[i][0] == 1]
    pts2_inliers = [pts2[i] for i in range(len(inliners)) if inliners[i][0] == 1]

    print(f"RANSAC inliers: {len(pts1_inliers)} / {len(pts1)}")
    return pts1_inliers, pts2_inliers


def get_warped_bounds(h_src, w_src, H):
    """
    Compute the bounding box of the warped source image.
    H operates on [y, x, 1] vectors (matching the project convention).
    Returns (min_y, min_x, max_y, max_x).
    """
    corners = [
        np.array([0, 0, 1]),
        np.array([0, w_src - 1, 1]),
        np.array([h_src - 1, 0, 1]),
        np.array([h_src - 1, w_src - 1, 1])
    ]

    ys, xs = [], []
    for corner in corners:
        p = H @ corner
        p = p / p[2]
        ys.append(p[0])
        xs.append(p[1])

    return int(np.floor(min(ys))), int(np.floor(min(xs))), \
           int(np.ceil(max(ys))), int(np.ceil(max(xs)))


def forwardWarping(source, H):
    """
    Forward warp source image using homography H.
    H operates on [y, x, 1] vectors.
    """
    print("Start forward warping")
    height, width, c = source.shape

    min_y, min_x, max_y, max_x = get_warped_bounds(height, width, H)

    out_h = max_y - min_y
    out_w = max_x - min_x

    output = np.zeros((out_h, out_w, c), dtype=source.dtype)

    for i in range(height):
        for j in range(width):
            point = np.array([i, j, 1], dtype=np.float64)  # [y, x, 1]
            new_coord = H @ point
            new_coord = new_coord / new_coord[2]

            nearest_y = round(new_coord[0])
            nearest_x = round(new_coord[1])

            out_row = int(nearest_y) - min_y
            out_col = int(nearest_x) - min_x

            if 0 <= out_row < out_h and 0 <= out_col < out_w:
                output[out_row, out_col] = source[i, j]

    return output, min_x, min_y


def backwardWarping(source, H):
    """
    Backward warp source image using homography H with bilinear interpolation.
    H operates on [y, x, 1] vectors.
    """
    print("Start backward warping")
    height, width, c = source.shape

    min_y, min_x, max_y, max_x = get_warped_bounds(height, width, H)

    out_w = max_x - min_x
    out_h = max_y - min_y

    print(f"offset_x: {min_x}\t offset_y: {min_y}")
    print(f"size_x: {out_w}\t size_y: {out_h}")

    output = np.zeros((out_h, out_w, c), dtype=source.dtype)
    H_inv = np.linalg.inv(H)

    for i in range(out_h):
        for j in range(out_w):
            # Output pixel in global coords
            global_y = i + min_y
            global_x = j + min_x
            point = np.array([global_y, global_x, 1], dtype=np.float64)

            src_pt = H_inv @ point
            src_pt = src_pt / src_pt[2]

            src_y = src_pt[0]
            src_x = src_pt[1]

            # Bounds check (need 1px margin for bilinear)
            if src_y < 0 or src_x < 0 or src_y >= height - 1 or src_x >= width - 1:
                continue

            # Bilinear interpolation
            x0 = int(np.floor(src_x))
            y0 = int(np.floor(src_y))
            x1 = x0 + 1
            y1 = y0 + 1

            a = src_x - x0  # horizontal weight
            b = src_y - y0  # vertical weight

            pixel = ((1 - a) * (1 - b) * source[y0, x0] +
                     a * (1 - b) * source[y0, x1] +
                     (1 - a) * b * source[y1, x0] +
                     a * b * source[y1, x1])

            output[i, j] = np.clip(pixel, 0, 255).astype(source.dtype)

    return output, min_x, min_y


def stitchImages(img1_warp, warp_offset_x, warp_offset_y, img2, H):
    print("Start stitching two images")

    h1w, w1w, c = img1_warp.shape
    h2, w2, _ = img2.shape

    warp_max_x = warp_offset_x + w1w
    warp_max_y = warp_offset_y + h1w

    mosaic_min_x = min(warp_offset_x, 0)
    mosaic_min_y = min(warp_offset_y, 0)
    mosaic_max_x = max(warp_max_x, w2)
    mosaic_max_y = max(warp_max_y, h2)

    mosaic_w = mosaic_max_x - mosaic_min_x
    mosaic_h = mosaic_max_y - mosaic_min_y

    print(f"Mosaic size: {mosaic_h} x {mosaic_w}")
    output = np.zeros((mosaic_h, mosaic_w, c), dtype=np.float64)

    # Place img2
    y2_start = 0 - mosaic_min_y
    x2_start = 0 - mosaic_min_x
    output[y2_start:y2_start + h2, x2_start:x2_start + w2] = img2.astype(np.float64)

    # Build mask of where img2 exists in the mosaic
    mask2 = np.zeros((mosaic_h, mosaic_w), dtype=np.uint8)
    mask2[y2_start:y2_start + h2, x2_start:x2_start + w2] = 1

    # Build mask and distance for img1_warp feathering
    mask1 = np.any(img1_warp != 0, axis=2).astype(np.uint8)
    dist1 = cv2.distanceTransform(mask1, cv2.DIST_L2, 5)

    feather_width = 200  # adjust to control blend zone
    dist1 = np.clip(dist1 / feather_width, 0, 1)

    # Place img1_warp with feathering only in overlap region
    y1_start = warp_offset_y - mosaic_min_y
    x1_start = warp_offset_x - mosaic_min_x

    for i in range(h1w):
        for j in range(w1w):
            if mask1[i, j]:
                oy = y1_start + i
                ox = x1_start + j
                if mask2[oy, ox]:
                    # Overlap region: blend with feathering
                    alpha = dist1[i, j]
                    output[oy, ox] = (alpha * img1_warp[i, j].astype(np.float64) +
                                      (1 - alpha) * output[oy,ox])
                    
                else:
                    # No overlap: img1 fully opaque
                    output[oy, ox] = img1_warp[i, j].astype(np.float64)

    return np.clip(output, 0, 255).astype(np.uint8)


if __name__ == "__main__":

    cv2.namedWindow('feature matching', cv2.WINDOW_AUTOSIZE)
    cv2.namedWindow('forward', cv2.WINDOW_AUTOSIZE)
    cv2.namedWindow('backward', cv2.WINDOW_AUTOSIZE)
    cv2.namedWindow('mosaic stitching', cv2.WINDOW_AUTOSIZE)

    combineImage = np.hstack((resized_1, resized_2))

    corner_pos = []
    corner2_pos = []

    corresp1 = []
    corresp2 = []

    homography_mat = None
    warp_img = None
    warp_off_x = 0
    warp_off_y = 0

    while True:
        cv2.imshow('feature matching', combineImage)

        k = cv2.waitKey(1) & 0xFF

        if k == ord('h'):
            print("Find Harris Corners...")
            # corner = cv2.goodFeaturesToTrack(gray1, 1000, 0.01, 10, useHarrisDetector=True, k=0.05)
            # corner2 = cv2.goodFeaturesToTrack(gray2, 1000, 0.01, 10, useHarrisDetector=True, k=0.05)


            corner =  HarrisCorner.detectHarrisCorners(gray1, 2, 3, 10, 1000)
            corner2 =  HarrisCorner.detectHarrisCorners(gray2, 2, 3, 10, 1000)
            corner_pos = []
            corner2_pos = []

            for c in corner:
                y = c[0]
                x = c[1]
                # x, y = c[0]
                # x = int(x)
                # y = int(y)
                top_left = (x - 3, y - 3)
                bottom_right = (x + 3, y + 3)
                cv2.rectangle(image1, top_left, bottom_right, color=(0, 0, 255), thickness=2)
                corner_pos.append((y, x))

            for c in corner2:
                # x, y = c[0]
                # x = int(x)
                # y = int(y)
                y = c[0]
                x = c[1]
                top_left = (x - 3, y - 3)
                bottom_right = (x + 3, y + 3)
                cv2.rectangle(image2, top_left, bottom_right, color=(0, 0, 255), thickness=2)
                corner2_pos.append((y, x))

            print(f"Corners found: image1={len(corner_pos)}, image2={len(corner2_pos)}")
            resized_1 = cv2.resize(image1, (w_sm, h_sm), interpolation=cv2.INTER_AREA)
            resized_2 = cv2.resize(image2, (w_sm, h_sm), interpolation=cv2.INTER_AREA)
            combineImage = np.hstack((resized_1, resized_2))

        if k == ord('c'):
            print("Finding correspondence...")
            patch1 = extractPatch(corner_pos, gray1, 21)
            patch2 = extractPatch(corner2_pos, gray2, 21)

            bestMatch = matchPatch(patch1, patch2)

            corresp1 = []
            corresp2 = []
            for m in bestMatch:
                i, j = m
                corresp1.append(corner_pos[i])
                corresp2.append(corner2_pos[j])

            print(f"Correspondences found: {len(corresp1)}")

            # Draw all matches
            combineImage = np.hstack((resized_1, resized_2))
            for i in range(len(corresp1)):
                rand_color = (random.randint(0, 255), random.randint(0, 125), random.randint(0, 255))
                y1, x1 = corresp1[i]
                y2, x2 = corresp2[i]

                x2 *= w_ratio
                y2 *= h_ratio 

                x2_draw = x2 + w

                if(hasResized):
                    cv2.line(combineImage, (int(x1 / 4), int(y1 / 4)),
                            (int(x2_draw / 4), int(y2 / 4)), rand_color, thickness=1)
                else:
                     cv2.line(combineImage, (int(x1), int(y1)),
                            (int(x2_draw), int(y2)), rand_color, thickness=1)

            # RANSAC to filter inliers, then compute homography
            inlier1, inlier2 = ransac_affine(corresp1, corresp2)

            for i in range(len(inlier1)):
                y1, x1 = inlier1[i]
                y2, x2 = inlier2[i]

                x2 *= w_ratio
                y2 *= h_ratio
                x2_draw = x2 + w
                if(hasResized):
                    cv2.line(combineImage, (int(x1 / 4), int(y1 / 4)),
                            (int(x2_draw / 4), int(y2 / 4)), (0, 255, 0), thickness=1)
                else:
                     cv2.line(combineImage, (int(x1), int(y1)),
                            (int(x2_draw), int(y2)), (0, 255, 0), thickness=1)

            print(f"Inliers used for homography: {len(inlier1)}")
            homography_mat = getHomographyMatrix(inlier1, inlier2)
                        
            print("Homography Matrix:")
            print(homography_mat)

        if k == ord('w'):
            fwd_img, fwd_ox, fwd_oy = forwardWarping(image1_original, homography_mat)
            resized_forward = cv2.resize(fwd_img, (w_sm, h_sm), interpolation=cv2.INTER_AREA)
            cv2.imshow('forward', resized_forward)

            warp_img, warp_off_x, warp_off_y = backwardWarping(image1_original, homography_mat)
            resized_backward = cv2.resize(warp_img, (w_sm, h_sm), interpolation=cv2.INTER_AREA)
            cv2.imshow('backward', resized_backward)

        if k == ord('s'):
            mosaic = stitchImages(warp_img, warp_off_x, warp_off_y,
                                  image2_original, homography_mat)
            mosaic_h_sz, mosaic_w_sz, _ = mosaic.shape
            if(hasResized):
                resized_stitched = cv2.resize(mosaic, (int(mosaic_w_sz/4), int(mosaic_h_sz/4)),
                                          interpolation=cv2.INTER_AREA)
            else:
                resized_stitched = cv2.resize(mosaic, (int(mosaic_w_sz), int(mosaic_h_sz)),
                                          interpolation=cv2.INTER_AREA)
            cv2.imshow('mosaic stitching', resized_stitched)

        if k == 27:
            break

    cv2.destroyAllWindows()