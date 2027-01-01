function J = jl(b)
% Pan ekseni (Z) etrafinda donen parcalarin ataleti; ag uzerinden (duz kenarli T10 kose dugumleri)
S = oku(b); sab = contains(S.ad,{'Sabit_Taban','Takviye_Kapak','Takviye_Taban','Pan_Motor','Pan_Kasnak_20T'});
P1 = S.X(S.T(:,1),:); P2 = S.X(S.T(:,2),:); P3 = S.X(S.T(:,3),:); P4 = S.X(S.T(:,4),:);
V = abs(dot(cross(P2-P1,P3-P1,2),P4-P1,2))/6; r2 = zeros(size(V));
for k = 1:2, q = [P1(:,k) P2(:,k) P3(:,k) P4(:,k)]; r2 = r2 + (sum(q.^2,2) + sum(q,2).^2)/20; end
Jp = accumarray(S.g, V.*S.rho(S.g).*r2, [numel(S.ad) 1]); Jp(sab) = 0; J = sum(Jp); m = accumarray(S.g,V.*S.rho(S.g),[numel(S.ad) 1]);
fprintf('J_L = %.3fe-4 kg m2, mu_J = %.2f (kayis, enkoder, vida haric); donen kutle %.0f g\n', J*1e4, J/(34e-7*9), 1000*sum(m(~sab)));
[s,i] = sort(Jp,'descend'); for k = 1:6, fprintf('   %-26s %.3fe-4\n', S.ad{i(k)}, s(k)*1e4); end
end
