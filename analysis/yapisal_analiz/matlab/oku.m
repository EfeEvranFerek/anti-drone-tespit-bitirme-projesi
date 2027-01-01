function S = oku(b)
% SolidWorks Simulation'dan aktarilan agi okur
N = readmatrix([b '_dugum.txt']); S.X = N(:,2:4); assert(isequal(N(:,1),(1:size(N,1))'));
E = readmatrix([b '_eleman.txt']); S.T = E(:,2:11); ne = size(E,1);
fid = fopen([b '_malzeme.txt']); C = textscan(fid,'%d %f %f %f %s'); fclose(fid);
S.E = C{2}; S.nu = C{3}; S.rho = C{4}; S.ad = C{5};
S.g = zeros(ne,1); L = readlines([b '_govde.txt']);
for i = 1:numel(L)
    if strlength(L(i)) == 0, continue; end
    v = sscanf(L(i),'%f'); m = v(1); e = reshape(v(2:end),16,[]); S.g(e(1,:)) = m;
end
assert(all(S.g > 0),'govdesi bilinmeyen eleman var');
L = readlines([b '_sabit.txt']); S.sabit = {};
for i = 1:numel(L), if strlength(L(i)) == 0, continue; end, v = sscanf(L(i),'%f'); v = reshape(v,4,[]); S.sabit{end+1} = unique(v(1,:))'; end
Y = readmatrix([b '_yd.txt']); S.U = Y(:,2:4);
end
