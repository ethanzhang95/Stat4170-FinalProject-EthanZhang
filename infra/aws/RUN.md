# Official timing run on AWS (plan v10, Section 5)

One c7i.2xlarge (8 vCPUs, Intel Sapphire Rapids, about $0.36/hour) in us-east-1, Ubuntu 24.04.
The run takes about 2 hours, so it costs about $1. The instance shuts itself down after 6 hours
no matter what, and that shutdown terminates it.

Run every command from your Mac in `~/Developer/EthanStat4170/Stat4170-FinalProject` unless it says
"on the instance". Replace `MY_KEY` with your key pair's name (AWS console, EC2, Key Pairs) and
`~/.ssh/MY_KEY.pem` with where you saved it.

## 1. Launch (Mac)

```
AMI=$(aws ssm get-parameter --region us-east-1 --name /aws/service/canonical/ubuntu/server/24.04/stable/current/amd64/hvm/ebs-gp3/ami-id --query Parameter.Value --output text)
MYIP=$(curl -s https://checkip.amazonaws.com)
SG=$(aws ec2 create-security-group --region us-east-1 --group-name stat4170-bench --description "SSH for the STAT 4170 timing run" --query GroupId --output text)
aws ec2 authorize-security-group-ingress --region us-east-1 --group-id $SG --protocol tcp --port 22 --cidr $MYIP/32
ID=$(aws ec2 run-instances --region us-east-1 --image-id $AMI --instance-type c7i.2xlarge --key-name MY_KEY \
  --security-group-ids $SG --instance-initiated-shutdown-behavior terminate \
  --block-device-mappings 'DeviceName=/dev/sda1,Ebs={VolumeSize=30,VolumeType=gp3}' \
  --query 'Instances[0].InstanceId' --output text)
aws ec2 wait instance-running --region us-east-1 --instance-ids $ID
IP=$(aws ec2 describe-instances --region us-east-1 --instance-ids $ID --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)
echo $ID $IP
```

(If `create-security-group` says the group already exists, use
`SG=$(aws ec2 describe-security-groups --region us-east-1 --group-names stat4170-bench --query 'SecurityGroups[0].GroupId' --output text)`.)

## 2. Copy the code and the data (Mac)

The data is licensed: it goes only to your own instance, which is terminated afterwards.

```
ssh -i ~/.ssh/MY_KEY.pem -o StrictHostKeyChecking=accept-new ubuntu@$IP 'sudo shutdown -h +360; mkdir -p ~/fp'
git archive HEAD | ssh -i ~/.ssh/MY_KEY.pem ubuntu@$IP 'tar -x -C ~/fp'
ssh -i ~/.ssh/MY_KEY.pem ubuntu@$IP 'mkdir -p ~/fp/data/mbo_bin/mbo ~/fp/data/models/final'
scp -i ~/.ssh/MY_KEY.pem data/mbo_bin/mbo/xnas-itch-spy-mbo-2026081[234].bin ubuntu@$IP:~/fp/data/mbo_bin/mbo/
scp -r -i ~/.ssh/MY_KEY.pem data/models/final/cpp ubuntu@$IP:~/fp/data/models/final/
```

## 3. Build and run (on the instance)

```
ssh -i ~/.ssh/MY_KEY.pem ubuntu@$IP
sudo apt-get update && sudo apt-get install -y build-essential cmake git tmux
cd ~/fp && tmux new -s bench 'sh infra/aws/bench.sh 2>&1 | tee bench.log'
```

Detach with `Ctrl-b` then `d`. You can close the laptop. Reattach later with
`ssh -i ~/.ssh/MY_KEY.pem ubuntu@$IP` then `tmux attach -t bench`. It's done when it prints
`done. Copy back ...`.

## 4. Copy the results back (Mac), then terminate

```
mkdir -p data/replay results
scp -r -i ~/.ssh/MY_KEY.pem ubuntu@$IP:~/fp/data/replay/final ubuntu@$IP:~/fp/data/replay/reps data/replay/
scp -r -i ~/.ssh/MY_KEY.pem ubuntu@$IP:~/fp/results/bench ubuntu@$IP:~/fp/bench.log results/
aws ec2 terminate-instances --region us-east-1 --instance-ids $ID
```

Check it's gone: `aws ec2 describe-instances --region us-east-1 --instance-ids $ID --query 'Reservations[0].Instances[0].State.Name'`
should say `shutting-down` or `terminated`.
