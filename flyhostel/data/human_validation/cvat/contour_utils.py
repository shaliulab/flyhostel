import logging

import cv2
import numpy as np


logger=logging.getLogger(__name__)


def overlap_fraction(contour1, contour2):
    """
    Fraction of the pixels of contour1 that contour2 covers: the same number as idtrackerai.blob._overlaps_with_fraction,
    which draws both contours on masks spanning from (0, 0) to the far corner of the two (the whole frame).
    Here the masks span only the bounding box of the two contours (same pixels drawn, same clip at the far corner and
    at 0), and pairs whose bounding boxes do not touch are 0 without drawing anything. ~100x faster on big frames.
    """
    all_points = np.vstack([contour1, contour2]).reshape(-1, 2)
    far = all_points.max(axis=0)                       # x, y: excluded, as the mask shape of idtrackerai
    origin = np.maximum(all_points.min(axis=0), 0)     # idtrackerai clips at 0
    p1 = contour1.reshape(-1, 2)
    p2 = contour2.reshape(-1, 2)
    lo1, hi1 = p1.min(axis=0), p1.max(axis=0)
    lo2, hi2 = p2.min(axis=0), p2.max(axis=0)
    shape = (far - origin)[::-1]
    if (shape <= 0).any():
        return 0.0
    if (hi1 < lo2).any() or (hi2 < lo1).any():
        # the filled contours do not share a pixel: intersection 0
        return 0.0

    shift = (-origin).astype(np.int32).reshape(1, 1, 2)
    mask = np.zeros(shape, np.uint8)
    self_mask = cv2.drawContours(mask.copy(), [contour1.astype(np.int32) + shift], -1, 255, -1)
    other_mask = cv2.drawContours(mask.copy(), [contour2.astype(np.int32) + shift], -1, 255, -1)
    self_area = self_mask.sum()
    if self_area == 0:
        return 0.0
    intersection = cv2.bitwise_and(self_mask, other_mask)
    return round(intersection.sum() / self_area, 3)

def contour_boxes(contours):
    """(n, 4) array of the x_min, y_min, x_max, y_max of the points of each contour"""
    if len(contours) == 0:
        return np.zeros((0, 4))
    return np.array([
        np.concatenate([points.min(axis=0), points.max(axis=0)])
        for points in (np.asarray(c).reshape(-1, 2) for c in contours)
    ])


def select_by_contour(contour, candidates, debug=False, frame=None, candidate_boxes=None):
    """
    Select one of several machine-made squares around each centroid (candidates) based on a human-made contour annotation (contour)
    
    The selected square will be that which maximizes the overlap with the human-made contour
    If 1) >1 square is fully contained in the annotation 2) none overlaps at all, or 3) there is a tie, a ValueError is raised

    Arguments:

        debug (bool): If True, print score assigned to each candidate contour in candidates

    Note:

    if the annotation does not overlap with any square, it is a 'de novo' annotation
    if the annotation fully contains 2 or more squares, the two squares are probably a failed NMS (Non Maximal Supression) artifact
    """
    if candidate_boxes is not None and not debug:
        # overlap_fraction is 0.0 for candidates whose bounding box does not touch the contour's:
        # computed here for all candidates at once, overlap_fraction only runs on the others
        points = contour.reshape(-1, 2)
        lo1, hi1 = points.min(axis=0), points.max(axis=0)
        touching = ~((hi1 < candidate_boxes[:, :2]).any(axis=1) | (candidate_boxes[:, 2:] < lo1).any(axis=1))
        scores = [
            overlap_fraction(contour, candidate) if touch else 0.0
            for candidate, touch in zip(candidates, touching)
        ]
        candidates = []
    else:
        scores=[]
    for candidate in candidates:
        if debug:
            mask=cv2.drawContours(
                frame.copy(),
                # np.zeros_like(frame),
                [candidate],
                -1, 255, -1
            )

            cv2.imwrite("mask.png", mask)
            
        scores.append(
            overlap_fraction(contour, candidate)
        )
    scores=np.array(scores)
    
    ties=np.diff(scores[scores>0])==0
    tied=any(ties)
    if tied:
        tied = tied and scores[scores>0][np.where(ties)[0]]==max(scores)

    de_novo=scores.sum()==0
    n_winners=(scores==1).sum()

    winner_tied=n_winners>1
    if debug:
        print("Scores: ", scores)
    if de_novo:
        # de novo
        match_idx=None
        n=0
    elif winner_tied:
        logger.debug(f"The annotated contour is fully contained in {n_winners} yolo boxes")
        match_idx=None
        n=-1
    elif tied:
        n_boxes=(np.diff(scores[scores>0])==0).sum()+1
        if n_boxes==2:
            logger.debug(f"The annotated contour equally overlaps with {n_boxes} yolo boxes")
        else:
            logger.error(f"The annotated contour equally overlaps with {n_boxes} yolo boxes")
        
        match_idx=None
        n=-1
    else:
        match_idx=np.argmax(scores)
        n=1
    return match_idx, n

def contour_centroid(contour):
    # Calculate Moments
    M = cv2.moments(contour)
    
    # Calculate the centroid if M["m00"] is not zero
    if M["m00"] != 0:
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
    else:
        raise ValueError
        cx, cy = 0, 0  # Set to some default value or handle the error

    return (cx, cy)

def select_by_centroid(contour, centroid_arr):

    centroid=np.array(contour_centroid(contour))

    distance=((centroid_arr - centroid)**2).sum(axis=1)**0.5
    match_idx=np.argmin(distance)
    return match_idx

def get_contour_list_from_yolo_centroids(centroid_arr, size=100):
    half_size=size//2
    contour_list=[]
    for animal in range(centroid_arr.shape[0]):
        x, y=centroid_arr[animal,:]
        contour=np.array([[x-half_size, y-half_size], [x+half_size, y-half_size], [x+half_size, y+half_size], [x-half_size, y+half_size]])
        contour=contour.reshape((4, 1, 2)).astype(np.int32)
        contour_list.append(contour)
    return contour_list


def polygon_to_blob(polygon, frame_width, frame_height, number_of_cols, original_resolution):
    
    contour=np.array(polygon).reshape((-1, 1, 2)).astype(np.int32)
    frame_idx_in_block=contour_to_frame_idx_in_block(contour, frame_width, frame_height, number_of_cols)
    if number_of_cols==1:
        contour=reproject_contour_uni_frame(contour, frame_width, frame_height, original_resolution)
    else:
        contour=reproject_contour(contour, frame_width, frame_height, original_resolution)

    x, y=contour_to_centroid(contour)
    # x=int(x / frame_width * original_resolution[0])
    # y=int(y / frame_height * original_resolution[1])

    return frame_idx_in_block, (x, y), contour
    
def rle_to_mask(rle, shape):
    """
    Convert RLE (run length encoding) to a binary mask.
    
    Parameters:
        rle (dict): RLE encoding with 'counts' and 'size' keys
        shape (tuple): The shape (height, width) of the mask
        
    Returns:
        np.array: Binary mask
    """
    counts = rle['counts']
    height, width = shape
    
    mask_flat = np.zeros(width * height, dtype=np.uint8)
    
    current_position = 0
    for i, count in enumerate(counts):
        if i % 2 == 0:
            # Skip background pixels
            current_position += count
        else:
            # Set object pixels to 1
            mask_flat[current_position:current_position+count] = 1
            current_position += count
    
    # Reshape the flat mask to the 2D shape
    return mask_flat.reshape((height, width)).T  # Transpose to correct orientation


def rle_to_blob(*args, frame_width, frame_height, number_of_cols, original_resolution, **kwargs):
    """
    Return frame in block, centroid and contour
    """
    mask=rle_to_mask(*args, **kwargs)
    # Find contours
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    assert len(contours)==1, "This annotation is segmented into >1 contour. Does it have a hole in it?"
    contour=contours[0]
    frame_idx_in_block=contour_to_frame_idx_in_block(contour, frame_width, frame_height, number_of_cols)
    if number_of_cols==1:
        contour=reproject_contour_uni_frame(contour, frame_width, frame_height, original_resolution)
    else:
        contour=reproject_contour(contour, frame_width, frame_height, original_resolution)

    x, y=contour_to_centroid(contour)
    
    return frame_idx_in_block, (x, y), contour


def contour_to_centroid(contour):
    from idtrackerai.animals_detection.segmentation_utils import _getCentroid

    x, y= _getCentroid(contour)
    return round(x, 2), round(y, 2)
    

def contour_to_frame_idx_in_block(contour, frame_width, frame_height, number_of_cols):
    """
    Return the frame count relative to the first frame of the block
    A block is a bunch of space images in a grid. 1 grid makes 1 blocks, and multiple blocks may make the image

    """
    col=contour[:,:,0]//frame_width
    row=contour[:,:,1]//frame_height
    frame_idx_in_block=(col+row*number_of_cols)[0].item()
    return frame_idx_in_block

def reproject_contour(contour, frame_width, frame_height, original_resolution):

    contour[:, :, 0]%=frame_width
    contour[:, :, 1]%=frame_height

    # projcting back in to the original resolution
    contour[:,:,0]=original_resolution[0]*contour[:,:,0]/frame_width
    contour[:,:,1]=original_resolution[1]*contour[:,:,1]/frame_height
    
    contour=contour.astype(np.int32)
    
    return contour


def reproject_contour_uni_frame(contour, frame_width, frame_height, original_resolution):

    # projcting back in to the original resolution
    contour[:,:,0]=original_resolution[0]*contour[:,:,0]/frame_width
    contour[:,:,1]=original_resolution[1]*contour[:,:,1]/frame_height
    
    contour=contour.astype(np.int32)
    
    return contour

