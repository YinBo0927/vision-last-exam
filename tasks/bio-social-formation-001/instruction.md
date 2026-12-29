# Match social formations in 3D

In a group of four mice, a pattern of movements can recur in a different part of the arena with individuals exchanging roles. Find which mouse plays each role, allowing the second pattern to be rotated as a whole and to run in either time direction.

## Video and identities

The silent video `/workspace/input.mp4` shows four synchronized views of the same scene in a 2 by 2 grid. The panels are 320 by 320 pixels each. Use frames 0 through 9127 at 15 frames per second. Image coordinates are local to a panel, with the top left pixel centered at (0,0), u right and v down. Ignore reflections.

Track two points on each animal. H is the midpoint in 3D of the two ear centers. B is the base of the tail where it joins the body. Maintain identities during contacts and use the other views and temporal continuity through occlusions. Assign IDs 1, 2, 3, 4 once at frame 0 using the following approximate [H, B] coordinates in the upper left panel, one line per ID in order.

```
[[146, 158], [186, 163]]
[[129, 140], [117, 192]]
[[162, 126], [196, 101]]
[[221, 155], [166, 143]]
```

## Matching rule

A query [a, b, L] compares the L consecutive frames starting at a with the L consecutive frames starting at b. For every mouse i at frame t, use the following 3D vectors in millimeters.

- M(i,t) = (H(i,t) + B(i,t)) / 2.
- C(i,t) = M(i,t) minus the mean of M over the four mice at that frame.
- D(i,t) = H(i,t) − B(i,t), pointing toward the head.

Consider all permutations p of the four IDs and both time directions s. Mouse i in the first interval is matched to mouse p(i) in the second. For r from 0 through L−1, pair frame t = a+r with frame u = b+r if s = 1, or u = b+L−1−r if s = −1. Keep the direction of the anatomical vectors unchanged when reversing time.

Let Q be a rotation by any angle about the world z axis. Use one constant Q for all mice and frames of a query. No reflections, tilting, rescaling, extra time shift or time warping. Define W(x,y,z) = x² + y² + 9z². Choose p and s giving the smallest possible sum over i and r after optimizing Q.

```
W(C(i,t) − Q C(p(i),u)) + 2.25 W(D(i,t) − Q D(p(i),u))
```

Return only the winning permutation and time direction. Use a separate optimization for each query.

## Calibration

The camera list is in row-major order, upper left, upper right, lower left, lower right. World z points upward. For a world column vector X, the camera coordinates are (A,Bc,Z) = R X + T using the fixed camera R below, distinct from the freely chosen rotation in the matching rule. Set x = A/Z, y = Bc/Z and d = 1 + k (x² + y²). The local pixel is u = cx + f d x, v = cy + f d y. The values include cropping and resizing.

```json
[{"R":[[-0.026997503,0.999224053,0.028677972],[0.998532922,0.028303683,-0.04616172],[-0.046937593,0.027389648,-0.998522243]],"T":[88.445627,61.560889,842.362326],"f":383.53636006,"cx":185.1,"cy":140.3,"k":-0.288303872},
{"R":[[0.954424023,0.266721662,0.133919156],[0.298344357,-0.864795279,-0.403880885],[0.008088873,0.425427644,-0.904956292]],"T":[-20.327692,8.618943,785.966538],"f":346.06567262,"cx":159.5,"cy":121.1,"k":-0.364529201},
{"R":[[-0.996221222,-0.034738451,-0.079602239],[-0.008247038,0.950221661,-0.311465537],[0.086459602,-0.309632096,-0.946917474]],"T":[-18.370531,145.477754,729.903067],"f":327.05938946,"cx":169.1,"cy":175.5,"k":-0.331001768},
{"R":[[-0.517598909,0.843097163,-0.14587167],[0.758652317,0.373384292,-0.533882789],[-0.395648875,-0.387003029,-0.832880918]],"T":[107.678094,173.761027,677.768189],"f":303.15506547,"cx":152.3,"cy":114.7,"k":-0.289038728}]
```

## Answer

Write `/workspace/answer.json` as a UTF-8 JSON object with exactly one key `"assignments"`. Its value must be a list of 56 lists of JSON integers `[p(1), p(2), p(3), p(4), s]` in query order. Each row must use IDs 1 through 4 exactly once in its first four positions and end in 1 or -1. No duplicate keys or extra fields. At most 65536 bytes. The score is 1 only if every entry matches.

## Queries

```
[4114, 6471, 65]
[5682, 1298, 39]
[8477, 937, 39]
[2011, 7642, 39]
[7510, 3067, 39]
[2079, 7974, 39]
[635, 7962, 82]
[6219, 1888, 39]
[4481, 8181, 39]
[7322, 2940, 51]
[8211, 6454, 82]
[635, 2232, 39]
[7251, 4034, 51]
[8117, 2970, 65]
[4039, 122, 39]
[6401, 2191, 39]
[7340, 3407, 39]
[2907, 8147, 39]
[2997, 735, 39]
[4403, 7190, 39]
[7021, 1866, 39]
[1833, 6395, 65]
[7919, 4443, 82]
[6038, 4104, 51]
[2836, 8902, 39]
[7510, 4040, 39]
[4503, 8472, 51]
[2673, 5299, 65]
[7931, 640, 39]
[8895, 7302, 51]
[3895, 137, 39]
[3405, 6993, 39]
[8400, 5706, 39]
[912, 6863, 39]
[8186, 3889, 39]
[5323, 2843, 65]
[6429, 2932, 51]
[7184, 1411, 51]
[4104, 8030, 51]
[7867, 883, 82]
[3168, 1073, 39]
[9003, 7010, 39]
[6888, 2089, 39]
[5277, 7902, 51]
[2882, 145, 39]
[3159, 7260, 51]
[8231, 2210, 51]
[1410, 4497, 51]
[7158, 1977, 65]
[1979, 6457, 65]
[4135, 7861, 51]
[6036, 2068, 51]
[6861, 3132, 82]
[921, 3121, 51]
[2880, 7631, 39]
[8222, 1394, 39]
```
