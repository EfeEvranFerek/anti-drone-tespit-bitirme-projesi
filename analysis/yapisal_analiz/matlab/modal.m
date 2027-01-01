function R = modal(b, nmod, Epetg, ikiNokta)
% Bagimsiz T10 cozucu: once yercekimi ile SolidWorks'e karsi dogrula, sonra ozdeger
S = oku(b); S.U = S.U/1000; X = S.X; T = S.T; n = size(X,1); ne = size(T,1); t0 = tic;
if nargin > 3 && ikiNokta, S.sabit{end+1} = find(abs(X(:,3)+0.215) < 1e-6); end
if nargin > 2 && ~isempty(Epetg), S.E(S.rho == 1300) = Epetg; end
global BURC; if ~isempty(BURC), i = contains(S.ad,'Tilt_Burc'); S.E(i) = BURC(1); S.nu(i) = 0.33; S.rho(i) = BURC(2); end
E = S.E(S.g); nu = S.nu(S.g); rho = S.rho(S.g);
ed = [1 2;2 3;1 3;1 4;2 4;3 4];
a = 0.585410196624969; c = 0.138196601125011; gp = [a c c c; c a c c; c c a c; c c c a]; gw = ones(4,1)/24;
% 15 noktali (derece 5) kural - kutle
q1 = 0.0919710780527230; q2 = 0.3197936278296299; q3 = 0.0563508326896291; q4 = 0.5 - q3;
f = @(v) [1-3*v v v v; v 1-3*v v v; v v 1-3*v v; v v v 1-3*v];
mp = [ones(1,4)/4; f(q1); f(q2); q4 q4 q3 q3; q4 q3 q4 q3; q4 q3 q3 q4; q3 q4 q4 q3; q3 q4 q3 q4; q3 q3 q4 q4];
mw = [8/405; ones(4,1)*0.01198951396316977; ones(4,1)*0.01151136787104540; ones(6,1)*5/567]/1; mw = mw/sum(mw)/6;
XE = permute(reshape(X(T',:),10,ne,3),[3 1 2]); % 3x10xne
K = zeros(30,30,ne); m = zeros(10,10,ne); fe = zeros(10,ne); V = zeros(ne,1);
lam = E.*nu./((1+nu).*(1-2*nu)); mu = E./(2*(1+nu));
for q = 1:4
    [~,dN] = sek(gp(q,:),ed); J = pagemtimes(XE,dN); dt = reshape(J(1,1,:).*(J(2,2,:).*J(3,3,:)-J(2,3,:).*J(3,2,:)) - J(1,2,:).*(J(2,1,:).*J(3,3,:)-J(2,3,:).*J(3,1,:)) + J(1,3,:).*(J(2,1,:).*J(3,2,:)-J(2,2,:).*J(3,1,:)),1,1,ne);
    assert(all(dt(:) > 0),'negatif jacobi'); G = pagemrdivide(repmat(dN,1,1,ne),J); w = gw(q)*dt;
    GG = pagemtimes(G,'none',G,'transpose');
    for i = 1:3, for j = 1:3
        A = pagemtimes(G(:,i,:),'none',G(:,j,:),'transpose');
        B = reshape(lam,1,1,[]).*A + reshape(mu,1,1,[]).*permute(A,[2 1 3]); if i == j, B = B + reshape(mu,1,1,[]).*GG; end
        K(i:3:30,j:3:30,:) = K(i:3:30,j:3:30,:) + w.*B; end, end
end
for q = 1:15
    [N,dN] = sek(mp(q,:),ed); J = pagemtimes(XE,dN); dt = J(1,1,:).*(J(2,2,:).*J(3,3,:)-J(2,3,:).*J(3,2,:)) - J(1,2,:).*(J(2,1,:).*J(3,3,:)-J(2,3,:).*J(3,1,:)) + J(1,3,:).*(J(2,1,:).*J(3,2,:)-J(2,2,:).*J(3,1,:));
    w = mw(q)*dt; V = V + w(:); m = m + w.*reshape(rho,1,1,[]).*(N*N'); fe = fe + N*(w(:).*rho)';
end
fprintf('kutle toplam %.2f g\n', sum(V.*rho)*1000);
dof = reshape(permute(cat(3,3*T-2,3*T-1,3*T),[3 2 1]),30,ne);
I = repmat(reshape(dof,30,1,ne),1,30,1); JJ = permute(I,[2 1 3]); Kg = sparse(I(:),JJ(:),K(:),3*n,3*n); clear K I JJ
I = repmat(reshape(T',10,1,ne),1,10,1); JJ = permute(I,[2 1 3]); Mg = sparse(I(:),JJ(:),m(:),n,n); clear m I JJ
Mg = kron(Mg,speye(3)); Kg = (Kg+Kg')/2; Mg = (Mg+Mg')/2;
fz = accumarray(reshape(T',[],1),fe(:),[n 1]); F = zeros(3*n,1); F(3:3:end) = -9.81*fz;
fix = unique(cat(1,S.sabit{:})); fr = setdiff((1:3*n)',[3*fix-2;3*fix-1;3*fix]); Kf = Kg(fr,fr); Mf = Mg(fr,fr); clear Kg
p = dissect(Kf); L = chol(Kf(p,p),'lower'); fprintf('serbestlik %d, faktor nnz %.0f M, sure %.0f s\n', numel(fr), nnz(L)/1e6, toc(t0)); Lt = L';
ip(p) = 1:numel(p); coz = @(x) subs2(Lt\(L\x(p)),ip);
u = zeros(3*n,1); u(fr) = coz(F(fr)); U = reshape(u,3,[])';
if nargin < 3
    hata = norm(U-S.U,'fro')/norm(S.U,'fro'); fprintf('YERCEKIMI KARSILASTIRMA: maks |u| kendi=%.6f mm, SolidWorks=%.6f mm, bagil fark=%.3g %%\n', max(vecnorm(U,2,2))*1e3, max(vecnorm(S.U,2,2))*1e3, 100*hata);
end
o.isreal = true; o.issym = true;
[Fi,D] = eigs(coz,numel(fr),Mf,nmod,'smallestabs','IsFunctionSymmetric',true,'Tolerance',1e-9); [w2,ix] = sort(diag(D)); Fi = Fi(:,ix); R.f = sqrt(w2)/2/pi;
R.P = zeros(3*n,nmod); R.P(fr,:) = Fi; R.S = S; top = sum(V.*rho);
r = zeros(numel(fr),3); for k = 1:3, z = zeros(3*n,1); z(k:3:end) = 1; r(:,k) = z(fr); end
gen = sum(Fi.*(Mf*Fi)); R.pay = ((Fi'*Mf*r).^2)./gen'/top;
fprintf('KALINTI maks %.2g\n', max(vecnorm(Kf*Fi - Mf*Fi*diag(w2))./vecnorm(Kf*Fi)));
yon = 'XYZ';
for k = 1:nmod
    P = reshape(R.P(:,k),3,[])'; e = zeros(numel(S.ad),1); for i = 1:numel(S.ad), z = unique(T(S.g==i,:)); e(i) = max(vecnorm(P(z,:),2,2)); end
    [ee,j] = sort(e,'descend'); fprintf('mod %d: %7.2f Hz  etkin kutle X/Y/Z = %4.1f %4.1f %4.1f %%  en cok: %s, %s\n', k, R.f(k), 100*R.pay(k,:), S.ad{j(1)}, S.ad{j(2)});
end
fprintf('toplam sure %.0f s\n', toc(t0));
if nargin < 3 || isempty(Epetg), save([b '_modal.mat'],'-struct','R','-v7.3'); end
end
function y = subs2(x,ip), y = x(ip); y = y(:); end
function [N,dN] = sek(l,ed)
l = l(:); dl = [-1 -1 -1;1 0 0;0 1 0;0 0 1]; N = [l.*(2*l-1); 4*l(ed(:,1)).*l(ed(:,2))];
dN = [(4*l-1).*dl; 4*(l(ed(:,1)).*dl(ed(:,2),:) + l(ed(:,2)).*dl(ed(:,1),:))];
end
