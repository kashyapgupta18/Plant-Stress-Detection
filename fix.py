with open('train.py', 'r', encoding='utf-8') as f:
    c = f.read()

c = c.replace('A.GaussNoise(var_limit=(5, 30), p=0.3)', 'A.GaussNoise(p=0.3)')
c = c.replace('A.CoarseDropout(max_holes=8, max_height=16, max_width=16, p=0.2)', 'A.CoarseDropout(num_holes_range=(1,8), hole_height_range=(8,16), hole_width_range=(8,16), p=0.2)')

with open('train.py', 'w', encoding='utf-8') as f:
    f.write(c)

print('All fixes applied!')