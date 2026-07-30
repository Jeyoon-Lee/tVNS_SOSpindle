eeglab; close('all');

exp_type = 'TB'; % change here
dir_path = fullfile('Data', exp_type);
files = dir(dir_path);
is_dir = [files.isdir] & ...
    ~ismember({files.name}, {'.', '..'}) & ...
    ~startsWith({files.name}, 'Unknown_');
folders = files(is_dir);

T = readtable("Data\Recording_metadata.xlsx");
if ~ismember('ZapLinePlus_noisefreqs', T.Properties.VariableNames)
    newCol = cell(height(T), 1);
    idx = find(strcmp(T.Properties.VariableNames,'Use_flag'));
    T = [ ...
        T(:,1:idx), ...
        table(newCol,'VariableNames',{'ZapLinePlus_noisefreqs'}), ...
        T(:,idx+1:end) ...
    ];
end

for i = 1:numel(folders)
    folder = folders(i);
    files = dir(fullfile(folder.folder, folder.name, '*.set'));
    files = files(~contains({files.name}, '_clean.set'));
    for j = 1:numel(files)
        cur_f = files(j);
        fpath = cur_f.folder;
        fname = cur_f.name;
        save_name = [fname(1:end-4), '_clean.set'];
        
        % pass if already generated
        clean_check = dir(fullfile(fpath, save_name));
        if ~isempty(clean_check)
            disp(['[SKIP] ', fname]);
            continue
        end

        t_name = replace(fname, 'raw.set', 'raw_clean_filt');
        idx = contains(string(T.fif_path), t_name);
        if (sum(idx)==1) && (T.Use_flag(idx)==1)

            EEG = pop_loadset(fname, fpath);
            n_eeg = EEG.nbchan -2; % 마지막 2 cols는 non-EEG 라고 가정. VIP: 13ch / TB: 15ch
            [EEG_clean, Config] = clean_data_with_zapline_plus(EEG.data(1:n_eeg,:), ...
                EEG.srate, ...
                plotResults = false, ...
                minfreq = 3);
            new_data = cat(1, EEG_clean, EEG.data(n_eeg+1:end, :));
            EEG.data = new_data;
            EEG = eeg_checkset(EEG);
            
            EEG = pop_saveset(EEG, ...
                'filename', save_name, ...
                'filepath', fpath, ...
                'savemode', 'onefile');

            if ~isempty(Config.noisefreqs)
                T.ZapLinePlus_noisefreqs(idx) = cellstr(join(string(Config.noisefreqs), ', '));
            end

        end

    end
end
writetable(T, "Data\Recording_metadata.xlsx");
disp("[DONE]")