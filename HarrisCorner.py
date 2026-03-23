import numpy as np
import cv2

image_gray = cv2.imread('image1.jpg', cv2.IMREAD_GRAYSCALE)
smooth_image = image_gray

def detectHarrisCorners(image, sigma, N, D, M):
    corners = []
    
    #Smooth image using gaussian with sigma
    ksize = 2*(3 * sigma) + 1 
    #ksize = 3
    image = image.astype(np.float64)
    smooth = cv2.GaussianBlur(image, (ksize,ksize), sigma, sigma)

    dx = np.array([[-1, 0, 1]])
    dy = np.array([[-1], [0],[1]])
    
    # sobel_x = np.array([
    # [1, 0, -1],
    # [2, 0, -2],
    # [1, 0, -1]])

    # sobel_y = sobel_x.T

    #partial derivative
    # gx = cv2.filter2D(smooth, -1, np.flip(dx), borderType=0)
    # gy = cv2.filter2D(smooth, -1, np.flip(dy), borderType=0)
    gx = cv2.Sobel(smooth, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(smooth, cv2.CV_64F, 0, 1, ksize=3)



    height, width = image.shape
    harris_map = np.zeros((height, width)) 

    # gx2 = gx*gx 
    # gy2 = gy*gy
    # gxgy = gx*gy

 
    #loop over each pixels to compute Harris score
    # for i in range(height):
    #     for j in range(width):
    #         gx_n = get_neighborhood(gx, j, i, N)
    #         gy_n = get_neighborhood(gy, j, i, N)

    #         sum_x2 = cv2.boxFilter(gx_n**2, -1, (N,N), normalize=False)
    #         sum_y2 = cv2.boxFilter(gy_n**2, -1, (N,N), normalize=False)
    #         sum_xy = cv2.boxFilter(gx_n*gy_n, -1, (N,N), normalize=False)

    #         Sx2 = np.floor(sum_x2[1][1])
    #         Sy2 = np.floor(sum_y2[1][1])
    #         Sxy = np.floor(sum_xy[1][1])


    #         k = 0.05
    #         #Harris score
    #         r = (Sx2*Sy2 - Sxy*Sxy) - k * ((Sx2 + Sy2)**2)               
    #         harris_map[i][j] = r

    # Compute these ONCE for the whole image
    Sx2 = cv2.boxFilter(gx * gx, -1, (N, N), normalize=False)
    Sy2 = cv2.boxFilter(gy * gy, -1, (N, N), normalize=False)
    Sxy = cv2.boxFilter(gx * gy, -1, (N, N), normalize=False)

    # Harris score for every pixel at once — no loop needed
    k = 0.02
    harris_map = (Sx2 * Sy2 - Sxy * Sxy) - k * ((Sx2 + Sy2) ** 2)
    temp_map = harris_map.copy()

    threshold = 0.01 * harris_map.max()
    for i in range(M):
    # each iteration find one max then suppress nearby pixel
        max_r = temp_map.max()
        if(max_r > threshold):
            # print(max_r)
            flat_indx = temp_map.argmax()
            max_y , max_x = np.unravel_index(flat_indx, temp_map.shape)
            corners.append([max_y, max_x])
            temp_map[max_y][max_x] = 1 # this max r has already been added, set to small to ignore it

            temp_map = suppression(max_y, max_x, D, temp_map)
    
    # corners_np = np.array(corners, dtype=np.float32).reshape(-1, 1, 2)
    # # cornerSubPix expects (x, y), so swap
    # corners_xy = corners_np[:, :, ::-1]
    # criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
    # cv2.cornerSubPix(image_gray, corners_xy, (5, 5), (-1, -1), criteria)
    # # Swap back to (y, x)
    # corners = [(int(round(c[0][1])), int(round(c[0][0]))) for c in corners_xy]

    return corners

    
def suppression(y, x, D, R):
    """
    Suppress nearby R scores given center point x,y, with radius D 
    """
    h,w = R.shape
    top = max(0, y-D)
    bottom = min(h-1, y+D)
    left = max(0, x - D)
    right = min(w-1, x+D)
    for i in range(top, bottom):
        for j in range(left, right):
            R[i][j] = 1
    return R

       
            
# slow here
def get_neighborhood(img, x, y, N): 
    """
    Extract an NxN neighborhood around (x, y) in the image.
    Border handling use zero padding
    """

    half = N // 2
    height, width = img.shape
    

    neighborhood = []
    for i in range( y - half, y + half +1 ):
        row = []    
        for j in range(x - half, x + half + 1):
            if i < 0 or j < 0 or i > height -1 or j> width - 1:
                row.append(0)
            # if i < 0 and j < 0 :
            #     row.append(img[0][0])
            # elif i < 0 and j > width -1:
            #     row.append(img[0][width -1])
            # elif i > height - 1 and j < 0:
            #     row.append(img[height - 1][0])
            # elif i > height - 1 and j > width - 1:
            #     row.append(img[height - 1][width - 1])
            #     #i > height-1 or j > width-1 
            # elif i < 0 :
            #     row.append(img[0][j])
            # elif i > height - 1:
            #     row.append(img[height-1][j])
            # elif j < 0  :
            #     row.append(img[i][0])
            # elif j > width - 1:
            #     row.append(img[i][width-1])
            else:
                row.append(img[i][j])
        
        neighborhood.append(row)

    return np.array(neighborhood, dtype=np.float64)


if __name__ == "__main__":

    cv2.namedWindow('Image', cv2.WINDOW_AUTOSIZE)
    print(image_gray.shape)
    h,w= image_gray.shape
    resized = cv2.resize(image_gray, (int(w/4), int(h/4)), interpolation=cv2.INTER_AREA)
    print("running..")
    output = detectHarrisCorners(resized, 2, 3, 10, 150)
    print("Corners Found: ")
    print(output)
    
    gray_BGR = cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR)
    while(1):        
        # cv2.imshow('Image', gray_BGR)
        cv2.imshow('Image',  gray_BGR)
        for corner in output:
            cv2.rectangle(gray_BGR, (corner[1]-3, corner[0]-3),(corner[1]+3, corner[0]+3) , color=(0,0,255), thickness=2)
        
        
        
        k = cv2.waitKey(1) & 0xFF
        if k == 27:
            break
