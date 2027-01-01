% Hangi parca esniyor: modal sekil degistirme enerjisinin parcalara dagilimi (T10, 4 nokta)
R = load([b '_modal.mat']); S = R.S; T = S.T; ne = size(T,1);
ed = [1 2;2 3;1 3;1 4;2 4;3 4]; a = 0.585410196624969; c = 0.138196601125011; gp = [a c c c; c a c c; c c a c; c c c a];
E = S.E(S.g); nu = S.nu(S.g); lam = E.*nu./((1+nu).*(1-2*nu)); mu = E./(2*(1+nu)); XE = permute(reshape(S.X(T',:),10,ne,3),[3 1 2]);
dl = [-1 -1 -1;1 0 0;0 1 0;0 0 1];
for k = 1:3
    P = reshape(R.P(:,k),3,[])'; UE = permute(reshape(P(T',:),10,ne,3),[3 1 2]); W = zeros(ne,1);
    for q = 1:4
        l = gp(q,:)'; dN = [(4*l-1).*dl; 4*(l(ed(:,1)).*dl(ed(:,2),:) + l(ed(:,2)).*dl(ed(:,1),:))];
        J = pagemtimes(XE,dN); H = pagemrdivide(pagemtimes(UE,dN),J); e = (H + permute(H,[2 1 3]))/2;
        dt = zeros(ne,1); for i = 1:ne, dt(i) = det(J(:,:,i)); end
        tr = squeeze(e(1,1,:)+e(2,2,:)+e(3,3,:)); W = W + dt/24.*(lam.*tr.^2/2 + mu.*squeeze(sum(e.^2,[1 2])));
    end
    Wb = accumarray(S.g,W,[numel(S.ad) 1]); fprintf('mod %d: %.2f Hz, 2W/w^2=%.4f (1 olmali)\n', k, R.f(k), 2*sum(W)/(2*pi*R.f(k))^2);
    [w,j] = sort(Wb/sum(Wb),'descend'); for i = 1:7, fprintf('    %-28s %5.1f %%\n', S.ad{j(i)}, 100*w(i)); end
end
