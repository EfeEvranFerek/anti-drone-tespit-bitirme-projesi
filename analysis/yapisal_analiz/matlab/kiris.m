% Ankastre kiris testi: ayni modal.m ve oku.m, bilinen analitik sonuc
addpath(fileparts(mfilename('fullpath'))); clear global BURC
L = 0.2; b = 0.010; h = 0.015; E = 2.46e9; nu = 0.35; ro = 1300; A = b*h; G = E/2/(1+nu); kap = 10*(1+nu)/(12+11*nu);
fprintf('Kiris %gx%gx%g mm, E=%g GPa nu=%g ro=%g\n', L*1e3, b*1e3, h*1e3, E/1e9, nu, ro);
% Euler-Bernoulli ve Timoshenko (Timoshenko: yuksek mertebeden 1B sonlu eleman, analitikle esdeger)
bl = [1.8751040687 4.6940911330]; I = [h*b^3 b*h^3]/12;
eb = zeros(2,2); ti = eb; for i = 1:2, eb(i,:) = bl.^2/(2*pi*L^2)*sqrt(E*I(i)/(ro*A)); ti(i,:) = timo(L,A,I(i),E,G,kap,ro); end
r = b/h; J = h*b^3*(1/3 - 0.21*r*(1 - r^4/12)); fb = sqrt(G*J/(ro*(I(1)+I(2))))/(4*L); fe = sqrt(E/ro)/(4*L);
for nn = [40 2 3; 80 4 6]'
    d = [tempname '_kiris']; agyaz(d,L,b,h,nn',E,nu,ro);
    R = modal(d,8,E); fprintf('--- ag %dx%dx%d\n', nn);
    P = R.P; X = R.S.X; ad = {'x egilme','y egilme','burulma','eksenel'};
    say = [0 0 0 0];
    for k = 1:8
        U = reshape(P(:,k),3,[])'; u = X(:,3) > max(X(:,3))-1e-9; x = X(u,1)-mean(X(u,1)); y = X(u,2)-mean(X(u,2));
        om = (x'*U(u,2)-y'*U(u,1))/sum(x.^2+y.^2)*h/2; [~,t] = max([abs(mean(U(u,1:2))) abs(om) abs(mean(U(u,3)))]); say(t) = say(t)+1; s = say(t);
        if t <= 2 && s <= 2, fprintf('%-9s %d: cozucu %9.2f | Euler %9.2f (%+.2f%%) | Timoshenko %9.2f (%+.2f%%)\n', ad{t}, s, R.f(k), eb(t,s), 100*(R.f(k)/eb(t,s)-1), ti(t,s), 100*(R.f(k)/ti(t,s)-1));
        elseif t > 2 && s == 1, z = [fb fe]; fprintf('%-9s 1: cozucu %9.2f | analitik %9.2f (%+.2f%%)\n', ad{t}, R.f(k), z(t-2), 100*(R.f(k)/z(t-2)-1)); end
    end
    delete([d '_*']);
end
function f = timo(L,A,I,E,G,kap,ro)
n = 20; [x,w] = gl(40); s = (x+1)/2*L; w = w*L/2; Ph = zeros(40,n); dP = Ph; % serbest uc, ankastre uc: s^k tabani (Legendre ile olceklenmis)
for k = 1:n, [p,dp] = leg(k-1,x); Ph(:,k) = (x+1).*p; dP(:,k) = (p+(x+1).*dp)*2/L; end
W = diag(w); K = [kap*G*A*dP'*W*dP, -kap*G*A*dP'*W*Ph; -kap*G*A*Ph'*W*dP, E*I*dP'*W*dP+kap*G*A*Ph'*W*Ph]; M = blkdiag(ro*A*Ph'*W*Ph, ro*I*Ph'*W*Ph);
e = sort(real(eig((K+K')/2,(M+M')/2))); f = sqrt(e(1:2))'/2/pi;
end
function [x,w] = gl(n), b = (1:n-1)./sqrt(4*(1:n-1).^2-1); [V,D] = eig(diag(b,1)+diag(b,-1)); x = diag(D); w = 2*V(1,:)'.^2; end
function [p,d] = leg(k,x), p0 = ones(size(x)); d0 = 0*x; if k == 0, p = p0; d = d0; return; end, p = x; d = p0; for j = 2:k, q = ((2*j-1)*x.*p-(j-1)*p0)/j; e = d0+(2*j-1)*p; p0 = p; d0 = d; p = q; d = e; end, end
function agyaz(d,L,b,h,nn,E,nu,ro)
nz = nn(1); nx = nn(2); ny = nn(3); [i,j,k] = ndgrid(0:nx,0:ny,0:nz); X = [i(:)*b/nx j(:)*h/ny k(:)*L/nz]; id = @(a,b,c) 1+a+(nx+1)*(b+(ny+1)*c);
[i,j,k] = ndgrid(0:nx-1,0:ny-1,0:nz-1); c = [i(:) j(:) k(:)]; T = [];
for p = perms(1:3)', a = c; v = id(a(:,1),a(:,2),a(:,3)); for q = p', a(:,q) = a(:,q)+1; v = [v id(a(:,1),a(:,2),a(:,3))]; end, T = [T; v]; end %#ok<AGROW>
v = dot(X(T(:,2),:)-X(T(:,1),:),cross(X(T(:,3),:)-X(T(:,1),:),X(T(:,4),:)-X(T(:,1),:),2),2); T(v<0,[3 4]) = T(v<0,[4 3]);
ed = [1 2;2 3;1 3;1 4;2 4;3 4]; ne = size(T,1); Q = zeros(6*ne,2); for q = 1:6, Q((q-1)*ne+(1:ne),:) = sort(T(:,ed(q,:)),2); end
[u,~,g] = unique(Q,'rows'); T = [T size(X,1)+reshape(g,ne,6)]; X = [X; (X(u(:,1),:)+X(u(:,2),:))/2]; n = size(X,1);
writematrix([(1:n)' X],[d '_dugum.txt'],'Delimiter',' '); writematrix([(1:ne)' T],[d '_eleman.txt'],'Delimiter',' '); writematrix([(1:n)' zeros(n,3)],[d '_yd.txt'],'Delimiter',' ');
f = fopen([d '_malzeme.txt'],'w'); fprintf(f,'%d %.10g %.10g %.10g Kiris%d\n',[1 E nu ro 1;2 E nu ro 2]'); fclose(f);
f = fopen([d '_govde.txt'],'w'); zo = mean(reshape(X(T(:,1:4),3),ne,4),2); for q = 1:2, e = find((zo > L/2) == (q == 2)); fprintf(f,'%d',q); fprintf(f,' %d 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0',e); fprintf(f,'\n'); end, fclose(f);
z = find(X(:,3) < 1e-9); f = fopen([d '_sabit.txt'],'w'); fprintf(f,' %d 0 0 0',z); fprintf(f,'\n'); fclose(f);
end
